#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
APP_DIR="$ROOT_DIR/Auralis.app"
CONTENTS="$APP_DIR/Contents"
MACOS_DIR="$CONTENTS/MacOS"
RES_DIR="$CONTENTS/Resources"

rm -rf "$ROOT_DIR/Local Agent.app" "$APP_DIR"
mkdir -p "$MACOS_DIR" "$RES_DIR"

echo "Compiling native macOS Auralis.app (Apple Silicon Swift)..."
export CLANG_MODULE_CACHE_PATH="/tmp/local-agent-module-cache"
mkdir -p "$CLANG_MODULE_CACHE_PATH"

swiftc -O \
  -module-cache-path "$CLANG_MODULE_CACHE_PATH" \
  -framework Cocoa \
  -framework WebKit \
  "$ROOT_DIR/macos/LocalAgentApp.swift" \
  -o "$MACOS_DIR/Auralis"

ICONSET="$ROOT_DIR/macos/AppIcon.iconset"
rm -rf "$ICONSET"
mkdir -p "$ICONSET"

swift -module-cache-path "$CLANG_MODULE_CACHE_PATH" - "$ICONSET" <<'SWIFT'
import Cocoa

let outDir = CommandLine.arguments[1]
let sizes: [(String, CGFloat)] = [
    ("icon_16x16.png", 16),
    ("icon_16x16@2x.png", 32),
    ("icon_32x32.png", 32),
    ("icon_32x32@2x.png", 64),
    ("icon_128x128.png", 128),
    ("icon_128x128@2x.png", 256),
    ("icon_256x256.png", 256),
    ("icon_256x256@2x.png", 512),
    ("icon_512x512.png", 512),
    ("icon_512x512@2x.png", 1024),
]

for (name, size) in sizes {
    let rep = NSBitmapImageRep(
        bitmapDataPlanes: nil,
        pixelsWide: Int(size),
        pixelsHigh: Int(size),
        bitsPerSample: 8,
        samplesPerPixel: 4,
        hasAlpha: true,
        isPlanar: false,
        colorSpaceName: .deviceRGB,
        bytesPerRow: 0,
        bitsPerPixel: 0
    )!
    NSGraphicsContext.saveGraphicsState()
    let ctx = NSGraphicsContext(bitmapImageRep: rep)!
    NSGraphicsContext.current = ctx
    let cg = ctx.cgContext

    let pad = size * 0.08
    let rect = CGRect(x: pad, y: pad, width: size - 2 * pad, height: size - 2 * pad)
    let corner = rect.width * 0.225
    let bgPath = CGPath(roundedRect: rect, cornerWidth: corner, cornerHeight: corner, transform: nil)
    cg.addPath(bgPath)
    cg.clip()

    let colors = [
        CGColor(red: 0.04, green: 0.36, blue: 0.68, alpha: 1.0),
        CGColor(red: 0.02, green: 0.56, blue: 0.66, alpha: 1.0),
        CGColor(red: 0.03, green: 0.14, blue: 0.28, alpha: 1.0),
    ] as CFArray
    let grad = CGGradient(colorsSpace: CGColorSpaceCreateDeviceRGB(), colors: colors, locations: [0.0, 0.52, 1.0])!
    cg.drawLinearGradient(grad, start: CGPoint(x: 0, y: size), end: CGPoint(x: size, y: 0), options: [])

    cg.resetClip()
    cg.addPath(bgPath)
    cg.setStrokeColor(CGColor(red: 1, green: 1, blue: 1, alpha: 0.14))
    cg.setLineWidth(max(1.0, size * 0.012))
    cg.strokePath()

    let cx = size * 0.5
    let cy = size * 0.5
    let w = size * 0.28
    let h = size * 0.11
    let strokeW = max(1.2, size * 0.036)
    cg.setLineCap(.round)
    cg.setLineJoin(.round)
    cg.setLineWidth(strokeW)

    let topY = cy + h * 0.95
    cg.setStrokeColor(CGColor(red: 0.93, green: 0.95, blue: 0.98, alpha: 1.0))
    cg.beginPath()
    cg.move(to: CGPoint(x: cx, y: topY + h))
    cg.addLine(to: CGPoint(x: cx + w, y: topY))
    cg.addLine(to: CGPoint(x: cx, y: topY - h))
    cg.addLine(to: CGPoint(x: cx - w, y: topY))
    cg.closePath()
    cg.strokePath()

    cg.setStrokeColor(CGColor(red: 0.60, green: 0.76, blue: 1.0, alpha: 0.92))
    cg.beginPath()
    cg.move(to: CGPoint(x: cx - w, y: cy))
    cg.addLine(to: CGPoint(x: cx, y: cy - h))
    cg.addLine(to: CGPoint(x: cx + w, y: cy))
    cg.strokePath()

    let botY = cy - h * 0.95
    cg.setStrokeColor(CGColor(red: 0.38, green: 0.62, blue: 1.0, alpha: 0.72))
    cg.beginPath()
    cg.move(to: CGPoint(x: cx - w, y: botY))
    cg.addLine(to: CGPoint(x: cx, y: botY - h))
    cg.addLine(to: CGPoint(x: cx + w, y: botY))
    cg.strokePath()

    NSGraphicsContext.restoreGraphicsState()
    let data = rep.representation(using: .png, properties: [:])!
    try! data.write(to: URL(fileURLWithPath: "\(outDir)/\(name)"))
}
SWIFT

python3 - "$ICONSET" "$RES_DIR/AppIcon.icns" <<'PY'
import struct, sys
from pathlib import Path

iconset = Path(sys.argv[1])
out_path = Path(sys.argv[2])
chunks = [
    (b"icp4", "icon_16x16.png"),
    (b"icp5", "icon_32x32.png"),
    (b"ic11", "icon_16x16@2x.png"),
    (b"ic12", "icon_32x32@2x.png"),
    (b"ic07", "icon_128x128.png"),
    (b"ic13", "icon_128x128@2x.png"),
    (b"ic08", "icon_256x256.png"),
    (b"ic14", "icon_256x256@2x.png"),
    (b"ic09", "icon_512x512.png"),
    (b"ic10", "icon_512x512@2x.png"),
]
body = bytearray()
for tag, fname in chunks:
    data = (iconset / fname).read_bytes()
    body += tag + struct.pack(">I", len(data) + 8) + data

header = b"icns" + struct.pack(">I", len(body) + 8)
out_path.write_bytes(header + body)
PY
rm -rf "$ICONSET"

cat > "$CONTENTS/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key>
    <string>Auralis</string>
    <key>CFBundleDisplayName</key>
    <string>Auralis</string>
    <key>CFBundleIdentifier</key>
    <string>local.auralis.app</string>
    <key>CFBundleVersion</key>
    <string>1.0</string>
    <key>CFBundleShortVersionString</key>
    <string>1.0</string>
    <key>CFBundleExecutable</key>
    <string>Auralis</string>
    <key>CFBundleIconFile</key>
    <string>AppIcon</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>LocalAgentProjectRoot</key>
    <string>$ROOT_DIR</string>
    <key>LSMinimumSystemVersion</key>
    <string>14.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSAppTransportSecurity</key>
    <dict>
        <key>NSAllowsLocalNetworking</key>
        <true/>
    </dict>
</dict>
</plist>
PLIST

echo "Built $APP_DIR successfully!"
