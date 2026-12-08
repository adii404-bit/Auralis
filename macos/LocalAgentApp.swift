import Cocoa
import WebKit
import Foundation

final class AppDelegate: NSObject, NSApplicationDelegate, NSWindowDelegate {
    var window: NSWindow!
    var webView: WKWebView!
    var backendProcess: Process?
    var targetURL: URL!

    func applicationDidFinishLaunching(_ notification: Notification) {
        setupMenus()

        if let envUrl = ProcessInfo.processInfo.environment["LOCAL_AGENT_URL"],
           let parsed = URL(string: envUrl) {
            self.targetURL = parsed
            setupWindow()
            loadWithRetry(url: parsed, attemptsLeft: 40)
        } else {
            let port = pickFreePort()
            self.targetURL = URL(string: "http://127.0.0.1:\(port)")!
            launchLocalBackend(port: port)
            setupWindow()
            loadWithRetry(url: self.targetURL, attemptsLeft: 80)
        }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        return true
    }

    func applicationWillTerminate(_ notification: Notification) {
        if let proc = backendProcess, proc.isRunning {
            proc.terminate()
        }
    }

    private func pickFreePort() -> Int {
        let sock = socket(AF_INET, SOCK_STREAM, 0)
        if sock < 0 { return 8765 }
        defer { close(sock) }
        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = in_port_t(0)
        addr.sin_addr = in_addr(s_addr: inet_addr("127.0.0.1"))
        let bindRes = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.bind(sock, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        if bindRes != 0 { return 8765 }
        var len = socklen_t(MemoryLayout<sockaddr_in>.size)
        _ = withUnsafeMutablePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                getsockname(sock, $0, &len)
            }
        }
        return Int(UInt16(bigEndian: addr.sin_port))
    }

    private func resolveProjectRoot() -> URL {
        let adjacent = Bundle.main.bundleURL.deletingLastPathComponent()
        if FileManager.default.fileExists(atPath: adjacent.appendingPathComponent(".venv/bin/python").path) {
            return adjacent
        }
        if let saved = Bundle.main.object(forInfoDictionaryKey: "LocalAgentProjectRoot") as? String {
            let candidate = URL(fileURLWithPath: saved)
            if FileManager.default.fileExists(atPath: candidate.appendingPathComponent(".venv/bin/python").path) {
                return candidate
            }
        }
        return adjacent
    }

    private func launchLocalBackend(port: Int) {
        let projectRoot = resolveProjectRoot()
        let pythonPath = projectRoot.appendingPathComponent(".venv/bin/python").path
        let appPyPath = projectRoot.appendingPathComponent("app.py").path

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: pythonPath)
        proc.arguments = [appPyPath, "--server-only", "--port", "\(port)"]
        proc.currentDirectoryURL = projectRoot
        proc.standardOutput = FileHandle.nullDevice
        proc.standardError = FileHandle.nullDevice

        do {
            try proc.run()
            self.backendProcess = proc
        } catch {
            let alert = NSAlert()
            alert.messageText = "Could not start Auralis backend"
            alert.informativeText = "Expected Python environment at \(pythonPath).\nError: \(error.localizedDescription)"
            alert.runModal()
            NSApp.terminate(nil)
        }
    }

    private func setupWindow() {
        let frame = NSRect(x: 0, y: 0, width: 1120, height: 740)
        let style: NSWindow.StyleMask = [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView]

        window = NSWindow(contentRect: frame, styleMask: style, backing: .buffered, defer: false)
        window.title = "Auralis"
        window.titleVisibility = .hidden
        window.titlebarAppearsTransparent = true
        window.isMovableByWindowBackground = true
        window.minSize = NSSize(width: 720, height: 520)
        window.backgroundColor = NSColor(calibratedRed: 0.024, green: 0.078, blue: 0.157, alpha: 1.0)
        window.delegate = self
        window.center()

        let config = WKWebViewConfiguration()
        config.preferences.setValue(true, forKey: "developerExtrasEnabled")

        webView = WKWebView(frame: window.contentView!.bounds, configuration: config)
        webView.autoresizingMask = [.width, .height]
        webView.setValue(false, forKey: "drawsBackground")

        window.contentView?.addSubview(webView)
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    private func loadWithRetry(url: URL, attemptsLeft: Int) {
        let healthURL = url.appendingPathComponent("api/health")
        var req = URLRequest(url: healthURL)
        req.timeoutInterval = 0.5

        URLSession.shared.dataTask(with: req) { [weak self] _, response, _ in
            guard let self = self else { return }
            if let http = response as? HTTPURLResponse, http.statusCode == 200 {
                DispatchQueue.main.async {
                    self.webView.load(URLRequest(url: url))
                }
            } else if attemptsLeft > 0 {
                DispatchQueue.global().asyncAfter(deadline: .now() + 0.15) {
                    self.loadWithRetry(url: url, attemptsLeft: attemptsLeft - 1)
                }
            } else {
                DispatchQueue.main.async {
                    let html = """
                    <html><body style="background:#061428;color:#eef6ff;font-family:-apple-system;display:flex;align-items:center;justify-content:center;height:100vh;margin:0;">
                    <div style="text-align:center;"><h3>Auralis backend did not respond</h3><p style="color:#a5c4dc;">Try running <code>.venv/bin/python app.py</code> in Terminal to inspect logs.</p></div>
                    </body></html>
                    """
                    self.webView.loadHTMLString(html, baseURL: nil)
                }
            }
        }.resume()
    }

    private func setupMenus() {
        let mainMenu = NSMenu()

        let appItem = NSMenuItem()
        mainMenu.addItem(appItem)
        let appMenu = NSMenu()
        appMenu.addItem(NSMenuItem(title: "Quit Auralis", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q"))
        appItem.submenu = appMenu

        let editItem = NSMenuItem()
        mainMenu.addItem(editItem)
        let editMenu = NSMenu(title: "Edit")
        editMenu.addItem(NSMenuItem(title: "Undo", action: Selector(("undo:")), keyEquivalent: "z"))
        editMenu.addItem(NSMenuItem(title: "Redo", action: Selector(("redo:")), keyEquivalent: "Z"))
        editMenu.addItem(NSMenuItem.separator())
        editMenu.addItem(NSMenuItem(title: "Cut", action: #selector(NSText.cut(_:)), keyEquivalent: "x"))
        editMenu.addItem(NSMenuItem(title: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c"))
        editMenu.addItem(NSMenuItem(title: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v"))
        editMenu.addItem(NSMenuItem(title: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a"))
        editItem.submenu = editMenu

        let winItem = NSMenuItem()
        mainMenu.addItem(winItem)
        let winMenu = NSMenu(title: "Window")
        winMenu.addItem(NSMenuItem(title: "Minimize", action: #selector(NSWindow.performMiniaturize(_:)), keyEquivalent: "m"))
        winMenu.addItem(NSMenuItem(title: "Close Window", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w"))
        winItem.submenu = winMenu

        NSApp.mainMenu = mainMenu
    }
}

let app = NSApplication.shared
let delegate = AppDelegate()
app.delegate = delegate
app.setActivationPolicy(.regular)
app.run()
