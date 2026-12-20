import AppKit
import Carbon.HIToolbox

/// Marking an area: a dimmed layer over every display; drag a rectangle, Esc or a click without a drag cancels.
/// Our own windows are never in a picture, so the layer is not in the one that follows.
@MainActor
final class AreaPicker {
    private var layers: [Layer] = []
    var active: Bool { !layers.isEmpty }
    private var done: ((CGRect, CGDirectDisplayID)?) -> Void = { _ in }

    /// `done` gets the area in global points from the top left of the main display, and the display it is on.
    func start(_ done: @escaping ((CGRect, CGDirectDisplayID)?) -> Void) {
        finish(nil)
        self.done = done
        for s in NSScreen.screens {
            guard let id = (s.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber).map({ CGDirectDisplayID($0.uint32Value) }) else { continue }
            let l = Layer(s, id: id) { [weak self] r in self?.finish(r) }
            layers.append(l)
            l.orderFrontRegardless()
        }
        let under = NSScreen.screens.first { $0.frame.contains(NSEvent.mouseLocation) }
        (layers.first { $0.screen == under } ?? layers.first)?.makeKey()
    }
    func finish(_ r: (CGRect, CGDirectDisplayID)?) {
        let l = layers; layers = []
        l.forEach { $0.orderOut(nil) }
        let d = done; done = { _ in }
        if !l.isEmpty { d(r) }
    }

    /// Global AppKit points (from the bottom left) to the window list's (from the top left of the main display).
    nonisolated static func topLeft(_ r: NSRect, mainHeight: CGFloat) -> CGRect {
        CGRect(x: r.minX, y: mainHeight - r.maxY, width: r.width, height: r.height)
    }

    final class Layer: NSPanel {
        let id: CGDirectDisplayID
        let report: ((CGRect, CGDirectDisplayID)?) -> Void
        init(_ s: NSScreen, id: CGDirectDisplayID, report: @escaping ((CGRect, CGDirectDisplayID)?) -> Void) {
            self.id = id; self.report = report
            super.init(contentRect: s.frame, styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: false)
            setFrame(s.frame, display: false)
            level = .screenSaver; isOpaque = false; backgroundColor = .clear; hasShadow = false
            isReleasedWhenClosed = false; collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
            sharingType = .none                     // nor in screen shares
            contentView = Marking(self)
        }
        override var canBecomeKey: Bool { true }
        override func sendEvent(_ e: NSEvent) {
            if e.type == .keyDown, e.keyCode == UInt16(kVK_Escape) { report(nil); return }
            super.sendEvent(e)
        }
        func ended(_ r: NSRect) {
            guard r.width >= 8, r.height >= 8 else { report(nil); return }
            let g = convertToScreen(r)
            report((AreaPicker.topLeft(g, mainHeight: NSScreen.screens.first?.frame.height ?? 0), id))
        }
    }

    final class Marking: NSView {
        weak var layer_: Layer?
        var from: NSPoint?, to: NSPoint?
        init(_ l: Layer) { layer_ = l; super.init(frame: .zero) }
        required init?(coder: NSCoder) { nil }
        override func acceptsFirstMouse(for e: NSEvent?) -> Bool { true }
        override func resetCursorRects() { addCursorRect(bounds, cursor: .crosshair) }
        var rect: NSRect? { guard let a = from, let b = to else { return nil }
            return NSRect(x: min(a.x, b.x), y: min(a.y, b.y), width: abs(a.x - b.x), height: abs(a.y - b.y)) }
        override func mouseDown(with e: NSEvent) { from = convert(e.locationInWindow, from: nil); to = from; needsDisplay = true }
        override func mouseDragged(with e: NSEvent) { to = convert(e.locationInWindow, from: nil); needsDisplay = true }
        override func mouseUp(with e: NSEvent) { to = convert(e.locationInWindow, from: nil); layer_?.ended(rect ?? .zero) }
        override func draw(_ d: NSRect) {
            NSColor.black.withAlphaComponent(0.35).setFill(); bounds.fill()
            let hint = "Drag over the part to ask about. Esc cancels." as NSString
            let a: [NSAttributedString.Key: Any] = [.font: NSFont.systemFont(ofSize: 14, weight: .medium), .foregroundColor: NSColor.white]
            let sz = hint.size(withAttributes: a)
            if rect == nil { hint.draw(at: NSPoint(x: bounds.midX - sz.width / 2, y: bounds.maxY - 120), withAttributes: a) }
            guard let r = rect else { return }
            NSColor.clear.setFill(); r.fill(using: .copy)
            NSColor.white.setStroke(); let p = NSBezierPath(rect: r.insetBy(dx: -1, dy: -1)); p.lineWidth = 1.5; p.stroke()
        }
    }
}
