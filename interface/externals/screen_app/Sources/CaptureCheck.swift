import AppKit
import ScreenCaptureKit
import SwiftUI

/// `open -n "Ghost AI.app" --args --check-capture report.txt`: what only a Mac with the permission can show.
/// It writes numbers, never a picture. A magenta window stands for "must not be in a picture": ours, and one of a
/// second process with a title that is on the list or not.
@MainActor
enum CaptureCheck {
    static func run(_ path: String) async {
        var lines: [String] = []
        func note(_ name: String, _ ok: Bool, _ more: String = "") { lines.append("\(ok ? "ok  " : "FAIL") \(name) \(more)") }
        func done() { try? (lines.joined(separator: "\n") + "\n").write(toFile: path, atomically: true, encoding: .utf8) }
        defer { done() }
        guard CGPreflightScreenCaptureAccess() else { note("permission", false); return }
        guard let front = Watcher.front() else { note("a window in front", false); return }
        // the display that is captured: the one the window in front is on (the window server counts from the top)
        let top = NSScreen.screens.first?.frame.maxY ?? 0
        let f = NSRect(x: front.frame.minX, y: top - front.frame.maxY, width: front.frame.width, height: front.frame.height)
        func shared(_ s: NSScreen) -> CGFloat { let r = s.frame.intersection(f); return r.isNull ? 0 : r.width * r.height }
        guard let screen = NSScreen.screens.max(by: { shared($0) < shared($1) }) else { note("a display", false); return }
        let spot = NSRect(x: screen.visibleFrame.midX - 200, y: screen.visibleFrame.midY - 150, width: 400, height: 300)

        func look(_ name: String, seen: Bool) async {
            let t = Date()
            do {
                let p = try await Watcher.display(holding: front), m = magenta(p.image)
                note(name, seen ? m > 0.005 : m == 0, String(format: "%.4f of %d x %d in %.2f s", m, p.image.width, p.image.height, Date().timeIntervalSince(t)))
            } catch { note(name, false, error.localizedDescription) }
        }

        // the check itself must be able to see a window, or "not there" proves nothing
        func visible(_ name: String) async {
            if let c = try? await Watcher.content(onScreen: true), let d = c.displays.max(by: { $0.frame.intersection(front.frame).width < $1.frame.intersection(front.frame).width }),
               let all = try? await Watcher.capture(SCContentFilter(display: d, excludingWindows: []), CGSize(width: 1280, height: 720)) {
                note(name + " shows in an unfiltered picture", magenta(all) > 0.005, String(format: "%.4f", magenta(all)))
            } else { note("an unfiltered picture", false) }
        }

        let w = window("", spot)
        try? await Task.sleep(for: .milliseconds(400))
        await visible("our window")
        await look("our window is not in a filtered picture", seen: false)
        w.sharingType = .none
        try? await Task.sleep(for: .milliseconds(300))
        await look("our window, not to be shared (like the question box), is not in one", seen: false)
        w.close()

        // macOS leaves out apps by their identity, not by process: a second copy of ourselves goes with us, so "another
        // app" has to be one with an identity of its own
        guard let mine = Bundle.main.executableURL, let other = otherApp(mine) else { note("a second app", false); return }
        defer { try? FileManager.default.removeItem(at: other.deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()) }
        for (what, program, title, seen) in [("a second copy of this app", mine, "ghost check copy", false), ("another app's window", other, "ghost check plain", true),
                                             ("a window with a listed title", other, "ghost check my bank", false)] {
            if title.hasSuffix("bank") && !Settings.isHidden(bundle: nil, title: title) { note("\"bank\" is no longer on the word list: not checked", true); continue }
            let p = Process()
            p.executableURL = program
            p.arguments = ["--marker", title, "\(spot.minX)", "\(spot.minY)", "\(spot.width)", "\(spot.height)"]
            do { try p.run() } catch { note("a second process", false, error.localizedDescription); continue }
            for _ in 0..<30 where !Watcher.windows().contains(where: { $0.pid == p.processIdentifier && $0.title == title }) { try? await Task.sleep(for: .milliseconds(100)) }
            note("the window \"\(title)\" is there", Watcher.windows().contains { $0.pid == p.processIdentifier && $0.title == title })
            let before = Watcher.windows().contains { $0.pid == p.processIdentifier }
            await visible(what)
            await look(what + (seen ? " shows" : " is not in a filtered picture"), seen: seen)
            if program == other, let id = (screen.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber).map({ CGDirectDisplayID($0.uint32Value) }) {
                // an area marked over it, as the owner would: the window fills it, or it is left out
                let g = AreaPicker.topLeft(spot.insetBy(dx: 60, dy: 60), mainHeight: NSScreen.screens.first?.frame.height ?? 0)
                do {
                    let s = try await Watcher().area(g, on: id), m = NSImage(data: s.jpeg)?.cgImage(forProposedRect: nil, context: nil, hints: nil).map(magenta) ?? -1
                    note(what + (seen ? " fills an area marked over it" : " is not in an area marked over it"), seen ? m > 0.9 : m == 0, String(format: "%.4f", m))
                } catch { note("an area", false, error.localizedDescription) }
            }
            if title == "ghost check plain", let win = Watcher.windows().first(where: { $0.pid == p.processIdentifier && $0.title == title }) {
                // the ring: places in a picture of the window and of the display come out where the window is
                let w = Watcher(), wanted = CGPoint(x: win.frame.minX + 0.1 * win.frame.width, y: win.frame.minY + 0.9 * win.frame.height)
                func off(_ q: CGPoint?) -> Double { q.map { hypot($0.x - wanted.x, $0.y - wanted.y) } ?? 9999 }
                if let s = try? await w.now(target: .window(win.id)) {
                    let d = off(await w.spot(Point(x: 0.1, y: 0.9, label: ""), in: s)); note("a place in a window is found on the screen", d < 2, String(format: "%.1f points off", d))
                    var moved = s; moved.place?.frame.size.width += 40
                    note("not when the window has another size", await w.spot(Point(x: 0.1, y: 0.9, label: ""), in: moved) == nil)
                    var other = s; other.place = Place(frame: win.frame.offsetBy(dx: 60, dy: -45))
                    note("nor when something else is there", await w.spot(Point(x: 0.1, y: 0.9, label: ""), in: other) == nil)
                } else { note("a picture of the marker window", false) }
                if let id = (screen.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber).map({ CGDirectDisplayID($0.uint32Value) }), let s = try? await w.now(target: .display(id)), let f = s.place?.frame {
                    let d = off(await w.spot(Point(x: (wanted.x - f.minX) / f.width, y: (wanted.y - f.minY) / f.height, label: ""), in: s))
                    note("a place in a picture of the display is found", d < 2, String(format: "%.1f points off", d))
                } else { note("a picture of the display", false) }
            }
            note("it was there all along", before && p.isRunning && Watcher.windows().contains { $0.pid == p.processIdentifier })
            p.terminate(); p.waitUntilExit()
        }

        // the field under a reply gets the keyboard when it is clicked, though the bar never takes it by itself
        do {
            let v = Voice(), kb = BarPanel(contentRect: .zero, styleMask: [.nonactivatingPanel, .borderless], backing: .buffered, defer: false)
            kb.isReleasedWhenClosed = false; kb.becomesKeyOnlyIfNeeded = true; kb.level = .statusBar; kb.field = { v.fieldAt }
            v.pose(.off, said: "check", reply: "check"); v.open = true
            let h = NSHostingController(rootView: VoiceBarView(voice: v)); h.sizingOptions = .preferredContentSize; kb.contentViewController = h
            kb.layoutIfNeeded(); kb.setFrameOrigin(spot.origin); kb.orderFrontRegardless(); try? await Task.sleep(for: .milliseconds(400))
            let before = kb.isKeyWindow
            for t in [NSEvent.EventType.leftMouseDown, .leftMouseUp] {
                if let e = NSEvent.mouseEvent(with: t, location: NSPoint(x: v.fieldAt.midX, y: kb.frame.height - v.fieldAt.midY), modifierFlags: [], timestamp: ProcessInfo.processInfo.systemUptime, windowNumber: kb.windowNumber, context: nil, eventNumber: 0, clickCount: 1, pressure: 1) { kb.sendEvent(e) }
            }
            try? await Task.sleep(for: .milliseconds(200))
            note("the field under a reply gets the keyboard when it is clicked", !before && kb.isKeyWindow && kb.firstResponder is NSTextView)
            kb.close()
        }

        // a word in small type in another app's window, found on the whole display from a guess that is far off; then the text
        // scrolls by three lines, as a log does, and it is found again
        let prepared = Date(); await Words.ready.value
        let took = Date().timeIntervalSince(prepared), log = Process()
        log.executableURL = other; log.arguments = ["--marker", "ghost check log", "\(spot.minX)", "\(spot.minY)", "\(spot.width)", "\(spot.height)"]
        if (try? log.run()) != nil, let id = (screen.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber).map({ CGDirectDisplayID($0.uint32Value) }) {
            for _ in 0..<30 where !Watcher.windows().contains(where: { $0.pid == log.processIdentifier && $0.title == "ghost check log" }) { try? await Task.sleep(for: .milliseconds(100)) }
            try? await Task.sleep(for: .milliseconds(300))
            let w = Watcher(), word = Point(x: 0.02, y: 0.97, label: "error", row: LogView.text(9)), t = Date()
            if let win = Watcher.windows().first(where: { $0.pid == log.processIdentifier }), var s = try? await w.now(target: .display(id), read: true) {
                func off(_ q: CGPoint?, _ up: CGFloat) -> Double { q.map { let r = LogView.place(9, up: up); return hypot($0.x - win.frame.minX - r.x, $0.y - (win.frame.maxY - r.y)) } ?? 9999 }
                let n = await s.lines?.value.count ?? 0; s.shrunk = true
                note("the text of the display is read", n > 5, String(format: "%d lines in %.1f s, prepared in %.1f s ", n, Date().timeIntervalSince(t), took) + Words.trouble)
                let at = await w.find(word, in: s), d = off(at, 0), r0 = LogView.place(9, up: 0)
                note("a word in small type is found on the screen", d < 5, String(format: "%.1f points off", d) + (at.map { String(format: " (%.1f across, %.1f down)", $0.x - win.frame.minX - r0.x, $0.y - (win.frame.maxY - r0.y)) } ?? ""))
                if let h = await s.exact(word)?.1 { lines.append("       first reading: \(h.box.minX * s.place!.frame.width - win.frame.minX) to \(h.box.maxX * s.place!.frame.width - win.frame.minX), \(h.before) \(h.want) \(h.after)") }
                if d >= 5 {                                      // (only the made-up window's own lines are written down)
                    for l in await s.lines?.value ?? [] where win.frame.contains(CGPoint(x: s.place!.frame.minX + l.box.midX * s.place!.frame.width, y: s.place!.frame.minY + l.box.midY * s.place!.frame.height)) {
                        lines.append("       \(Int(l.box.midX * s.place!.frame.width - win.frame.minX)), \(Int(win.frame.maxY - l.box.midY * s.place!.frame.height)): " + l.words.map(\.text).joined(separator: " "))
                    }
                    lines.append("       window \(win.frame) in \(s.place!.frame), picture \(s.image?.size ?? .zero), in front of it: \(Watcher.windows().prefix { $0.id != win.id }.filter { $0.frame.intersects(win.frame) }.map { "\($0.app)/\($0.layer)" })")
                    lines.append("       wanted \(LogView.place(9, up: 0)): \(LogView.text(9))")
                }
                try? await Task.sleep(for: .seconds(max(0, LogView.scrolls + 1 - Date().timeIntervalSince(t))))
                let e = off(await w.find(word, in: s), LogView.by); note("and again after its window scrolled", e < 5, String(format: "%.1f points off", e))
            } else { note("a picture of the log window", false) }
            log.terminate(); log.waitUntilExit()
        } else { note("a window with text", false) }

        for whole in [false, true] {
            let t = Date()
            do {
                let s = try await Watcher().now(wholeScreen: whole)
                note(whole ? "a question about the whole screen" : "a question about the window", (s.image?.size.width ?? 0) > 100, String(format: "%d KB in %.2f s", s.jpeg.count / 1024, Date().timeIntervalSince(t)))
            } catch ScreenError.hidden { note("the window in front is hidden, as set", true) } catch { note("a question's picture", false, error.localizedDescription) }
        }
    }

    /// A copy of this program as an app with another identity; it only draws the marker window.
    private static func otherApp(_ program: URL) -> URL? {
        let f = FileManager.default, app = f.temporaryDirectory.appendingPathComponent("ghost-check-\(UUID().uuidString).app")
        let macos = app.appendingPathComponent("Contents/MacOS"), copy = macos.appendingPathComponent("marker")
        let info: [String: Any] = ["CFBundleIdentifier": "local.ghost.check-marker", "CFBundleExecutable": "marker", "CFBundleName": "Ghost check", "CFBundlePackageType": "APPL"]
        do {
            try f.createDirectory(at: macos, withIntermediateDirectories: true)
            try f.copyItem(at: program, to: copy)
            try PropertyListSerialization.data(fromPropertyList: info, format: .xml, options: 0).write(to: app.appendingPathComponent("Contents/Info.plist"))
            let sign = Process()
            sign.executableURL = URL(fileURLWithPath: "/usr/bin/codesign"); sign.arguments = ["--force", "--sign", "-", app.path]
            sign.standardError = FileHandle.nullDevice
            try sign.run(); sign.waitUntilExit()
            return sign.terminationStatus == 0 ? copy : nil
        } catch { return nil }
    }

    @discardableResult
    private static func window(_ title: String, _ r: NSRect) -> NSWindow {
        let w = NSWindow(contentRect: r, styleMask: title.isEmpty ? .borderless : .titled, backing: .buffered, defer: false)
        w.title = title; w.isRestorable = false; w.isReleasedWhenClosed = false
        w.backgroundColor = NSColor(srgbRed: 1, green: 0, blue: 1, alpha: 1); w.level = .floating
        w.orderFrontRegardless()
        return w
    }
    private static var kept: NSWindow?
    /// The second process: one window, gone after 20 seconds whatever happens.
    static func marker(_ title: String, _ r: NSRect) {
        NSApplication.shared.setActivationPolicy(.accessory)
        kept = window(title, r)
        if title.hasSuffix("log"), let w = kept {
            let v = LogView(frame: NSRect(origin: .zero, size: r.size)); w.contentView = v
            Task { try? await Task.sleep(for: .seconds(LogView.scrolls)); v.up = LogView.by; v.needsDisplay = true }
        }
        Task { try? await Task.sleep(for: .seconds(20)); exit(0) }
    }

    /// The share of clearly magenta pixels.
    static func magenta(_ image: CGImage) -> Double {
        let w = 640, h = 360
        var px = [UInt8](repeating: 0, count: w * h * 4)
        px.withUnsafeMutableBytes { p in
            CGContext(data: p.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                      bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)?.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
        }
        var n = 0
        for i in stride(from: 0, to: px.count, by: 4) where px[i] > 225 && px[i + 1] < 70 && px[i + 2] > 225 { n += 1 }
        return Double(n) / Double(w * h)
    }
}

/// A made-up log in small type that scrolls once.
private final class LogView: NSView {
    static let scrolls: TimeInterval = 9, by: CGFloat = 45, font = NSFont.monospacedSystemFont(ofSize: 11, weight: .regular)
    var up: CGFloat = 0
    static func text(_ i: Int) -> String { "10:\(10 + i):07 ferry \(i % 4 == 1 ? "error" : "ready") at pier \(["two", "six", "ten"][i % 3])" }
    /// The middle of "error" in line i, from the bottom left of the window.
    static func place(_ i: Int, up: CGFloat) -> CGPoint { CGPoint(x: 10 + 17.5 * font.maximumAdvancement.width, y: 280 - CGFloat(i) * 15 + up + 7) }
    override func draw(_ r: NSRect) {
        NSColor.white.setFill(); bounds.fill()
        for i in 0..<22 { NSAttributedString(string: LogView.text(i), attributes: [.font: LogView.font, .foregroundColor: NSColor.black]).draw(at: NSPoint(x: 10, y: 280 - CGFloat(i) * 15 + up)) }
    }
}
