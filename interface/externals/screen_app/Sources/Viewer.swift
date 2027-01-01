import AppKit
import SwiftUI

/// A picture to look at in a window of its own. `data`: the file as it came, for Save; nil for a picture of the screen, which the app never keeps.
struct Large {
    let image: NSImage, title: String
    var data: Data?, file = "", mark: Point?
    /// The name it is saved under: the file's own, or the title with the ending of what it is.
    var name: String {
        let n = (file.isEmpty ? title : file).trimmingCharacters(in: CharacterSet(charactersIn: ". ")), known = ["png", "jpg", "jpeg", "gif", "webp", "heic", "tif", "tiff", "bmp", "svg", "avif"]
        let e = (n as NSString).pathExtension, has = known.contains(e.lowercased())
        var stem = has ? (n as NSString).deletingPathExtension : n
        while stem.utf8.count > 200 { stem.removeLast() }                // (the disk takes 255 bytes)
        return (stem.isEmpty ? "picture" : stem) + "." + (has ? e : Large.ending(data ?? Data()))
    }
    static func ending(_ d: Data) -> String {
        let b = [UInt8](d.prefix(12)), head = String(decoding: d.prefix(1024), as: UTF8.self)
        if b.starts(with: [0xFF, 0xD8]) { return "jpg" }
        if b.starts(with: [0x49, 0x49, 0x2A, 0]) || b.starts(with: [0x4D, 0x4D, 0, 0x2A]) { return "tiff" }
        if head.hasPrefix("GIF8") { return "gif" }
        if head.hasPrefix("RIFF") { return "webp" }
        if b.count == 12, b[4...7].elementsEqual("ftyp".utf8) { return b[8...10].elementsEqual("avi".utf8) ? "avif" : "heic" }
        return head.contains("<svg") ? "svg" : "png"
    }
    @MainActor func save(in folder: URL? = nil) throws -> URL {
        guard let data, let dir = folder ?? Page.Guide.folder ?? FileManager.default.urls(for: .downloadsDirectory, in: .userDomainMask).first else { throw CocoaError(.fileNoSuchFile) }
        let u = Page.Guide.free(name, in: dir)
        try data.write(to: u, options: .withoutOverwriting)
        DistributedNotificationCenter.default().post(name: Notification.Name("com.apple.DownloadFileFinished"), object: u.path)      // the Dock's Downloads stack jumps
        return u
    }
}

/// The window a picture is enlarged in: one at a time, beside the window it was opened from.
@MainActor final class LargeWindow {
    private(set) var window: AskPanel?
    private var opening: Task<Void, Never>?
    var inScreenshots = false
    var slide: (NSWindow, CGFloat) -> Void = { w, x in w.setFrameOrigin(NSPoint(x: x, y: w.frame.minY)) }
    /// How long ago the last click was. Nothing moves under a double click: its second half would land on whatever is there by then.
    var click: () -> Double = { CGEventSource.secondsSinceLastEventType(.combinedSessionState, eventType: .leftMouseDown) }
    static let twice = min(NSEvent.doubleClickInterval, 1)

    /// `inset`: the clear edge around the source's own surface.
    func show(_ it: Large, from source: NSWindow, inset: CGFloat = 0) {
        let second = opening != nil                      // the double click is over: nothing to wait for
        opening?.cancel()
        opening = Task { [weak self, weak source] in
            while !second, let s = self?.click(), s < LargeWindow.twice { try? await Task.sleep(for: .seconds(LargeWindow.twice - s + 0.01)); if Task.isCancelled { return } }
            guard !Task.isCancelled, let self, let source else { return }
            self.opening = nil; self.open(it, from: source, inset: inset)
        }
    }
    func putAway() { opening?.cancel(); opening = nil; window?.close() }
    private func open(_ it: Large, from source: NSWindow, inset: CGFloat) {
        if let w = window, w.isVisible, let now = (w.contentView as? Viewer)?.it, now.image === it.image || it.data != nil && now.data == it.data { w.makeKeyAndOrderFront(nil); return }
        window?.close()
        let shown = source.isVisible
        guard let screen = (shown ? source.screen : nil) ?? NSScreen.main else { return }
        let k = screen.backingScaleFactor, size = Viewer.size(it.image, scale: k)
        let w = AskPanel(contentRect: NSRect(origin: .zero, size: Viewer.least), styleMask: [.nonactivatingPanel, .titled, .closable, .resizable], backing: .buffered, defer: false)
        let title = w.frame.height - Viewer.least.height
        let (at, box) = Viewer.place(CGSize(width: size.width, height: size.height + Viewer.strip + title), beside: shown ? source.frame.insetBy(dx: inset, dy: inset) : nil, in: screen.visibleFrame)
        w.title = it.title; w.isReleasedWhenClosed = false; w.isRestorable = false; w.inScreenshots = inScreenshots
        w.level = source.level                           // (the voice bar lies above ordinary windows, so the picture has to as well)
        w.hidesOnDeactivate = false; w.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        w.contentMinSize = NSSize(width: 320, height: 160); w.contentView = Viewer(it, scale: k)
        let from = source.frame.minX, to = box.map { $0.x - inset } ?? from, keys = source.isKeyWindow
        if to != from { slide(source, to) }
        w.onClose = { [weak self, weak w, weak source] in
            w?.contentView = nil                         // the picture goes with the window
            if let self, self.window === w { self.window = nil }
            guard let source else { return }
            if to != from, abs(source.frame.minX - to) < 1 { self?.slide(source, from) }      // (not when it was moved since)
            if keys, source.isVisible { source.makeKey() }
        }
        window = w
        w.setFrame(at, display: true)
        w.makeKeyAndOrderFront(nil)
    }
    /// Where a window that appears now has to stand so that it does not lie on the picture; nil when it does not, or has no room.
    func aside(_ f: NSRect, inset: CGFloat, in v: NSRect) -> CGFloat? {
        guard let w = window, w.isVisible else { return nil }
        let b = f.insetBy(dx: inset, dy: inset)
        guard b.intersects(w.frame) else { return nil }
        return [w.frame.minX - Viewer.gap - b.width, w.frame.maxX + Viewer.gap].filter { $0 >= v.minX && $0 + b.width <= v.maxX }.min { abs($0 - b.minX) < abs($1 - b.minX) }.map { $0 - inset }
    }
}

/// The picture window's content: the picture, which can be zoomed and moved, over a strip with the buttons.
@MainActor final class Viewer: NSView {
    nonisolated static let strip: CGFloat = 40, gap: CGFloat = 12, least = CGSize(width: 360, height: 240)
    let it: Large, scroll = NSScrollView()
    private(set) var fits = true                        // the whole picture, whatever the window's size
    private let canvas: Canvas, state = ViewerState()

    init(_ it: Large, scale: CGFloat) {
        self.it = it
        canvas = Canvas(it, size: Viewer.size(it.image, scale: scale))
        super.init(frame: NSRect(origin: .zero, size: Viewer.least))
        scroll.contentView = Middle(); scroll.documentView = canvas
        scroll.hasVerticalScroller = true; scroll.hasHorizontalScroller = true; scroll.autohidesScrollers = true; scroll.scrollerStyle = .overlay
        scroll.drawsBackground = true; scroll.backgroundColor = .black
        scroll.allowsMagnification = true; scroll.maxMagnification = 8; scroll.minMagnification = 0.02
        addSubview(scroll)
        let s = NSHostingView(rootView: ViewerStrip(state: state, saves: it.data != nil, out: { [weak self] in self?.step(1 / 1.25) }, into: { [weak self] in self?.step(1.25) },
                                                    fit: { [weak self] in self?.fit() }, real: { [weak self] in self?.zoom(1) }, save: { [weak self] in self?.save() }))
        s.sizingOptions = []; addSubview(s); bottom = s
        if it.mark != nil {                              // a ring keeps its size and its words, however large the picture is
            let r = Over(rootView: AnyView(EmptyView())); r.sizingOptions = []; addSubview(r); ring = r
        }
        canvas.twice = { [weak self] p in guard let self else { return }; if self.fits { self.zoom(self.whole < 0.99 ? 1 : self.whole * 2, at: p) } else { self.fit() } }
        scroll.contentView.postsBoundsChangedNotifications = true
        NotificationCenter.default.addObserver(self, selector: #selector(moved), name: NSView.boundsDidChangeNotification, object: scroll.contentView)
        setAccessibilityLabel("The picture, enlarged")
    }
    required init?(coder: NSCoder) { nil }
    private var bottom: NSView!, ring: Over?
    /// Lies over the picture, and lets every click through.
    private final class Over: NSHostingView<AnyView> { override func hitTest(_ p: NSPoint) -> NSView? { nil } }
    private(set) var ringAt: CGPoint?                   // from the top left of the picture's area; nil while its place is out of sight
    private func placeRing() {
        guard let ring, let m = it.mark else { return }
        let p = convert(NSPoint(x: m.x * canvas.bounds.width, y: (1 - m.y) * canvas.bounds.height), from: canvas), at = CGPoint(x: p.x, y: scroll.frame.maxY - p.y), area = scroll.frame.size
        let seen = CGRect(origin: .zero, size: area).insetBy(dx: -1, dy: -1).contains(at) ? at : nil
        guard seen != ringAt || ring.frame != scroll.frame else { return }
        ringAt = seen; ring.frame = scroll.frame
        ring.rootView = seen.map { AnyView(RingView(at: $0, label: m.label, size: area)) } ?? AnyView(EmptyView())
    }
    override func layout() {
        super.layout()
        laying = true; defer { laying = false }
        if inLiveResize { grown = true }
        bottom.frame = NSRect(x: 0, y: 0, width: bounds.width, height: Viewer.strip)
        scroll.frame = NSRect(x: 0, y: Viewer.strip, width: bounds.width, height: max(0, bounds.height - Viewer.strip))
        if fits { fit() }
        placeRing()
    }
    /// One pixel of the picture on one pixel of the screen.
    static func size(_ i: NSImage, scale: CGFloat) -> CGSize {
        let r = i.representations.first, w = r?.pixelsWide ?? 0, h = r?.pixelsHigh ?? 0
        return CGSize(width: max(1, w > 0 ? CGFloat(w) / scale : i.size.width), height: max(1, h > 0 ? CGFloat(h) / scale : i.size.height))      // (a drawing has no pixels)
    }
    private var whole: CGFloat { min(grown ? 8 : 1, max(0.02, min(scroll.frame.width / canvas.frame.width, scroll.frame.height / canvas.frame.height))) }
    var level: CGFloat { scroll.magnification }
    func fit() { guard scroll.frame.width > 0, scroll.frame.height > 0 else { return }; scroll.magnification = whole; fits = true; tell() }
    func zoom(_ to: CGFloat, at p: NSPoint? = nil) {
        let c = scroll.contentView.bounds
        scroll.setMagnification(min(8, max(min(whole, 0.1), to)), centeredAt: p ?? NSPoint(x: c.midX, y: c.midY)); fits = false; tell()
    }
    func step(_ by: CGFloat) { zoom(level * by) }
    private var laying = false, grown = false           // grown: the owner made the window larger, so a small picture may grow with it
    /// Zoomed or moved, by a pinch too.
    @objc private func moved() { if !laying { if abs(level - whole) > 0.001 { fits = false }; tell() }; placeRing() }
    private func tell() { let p = Int((level * 100).rounded()); if state.percent != p { state.percent = p }; if state.fits != fits { state.fits = fits } }
    func save() {
        guard it.data != nil else { return }
        do { state.note = "Saved in Downloads: " + (try it.save()).lastPathComponent } catch { state.note = "Not saved: " + error.localizedDescription }
    }
    var note: String { state.note }
    override func performKeyEquivalent(with e: NSEvent) -> Bool {
        guard e.modifierFlags.intersection([.command, .option, .control]) == .command else { return super.performKeyEquivalent(with: e) }
        switch e.characters?.lowercased() {
        case "+", "=": step(1.25)
        case "-": step(1 / 1.25)
        case "0": fit()
        case "1": zoom(1)
        case "s" where it.data != nil: if !e.isARepeat { save() }
        default: return super.performKeyEquivalent(with: e)
        }
        return true
    }

    /// Where the picture goes, beside the window it was opened from. That one moves only as far as the picture needs. With too little room
    /// for both, the picture lies in the middle and `box` stays.
    nonisolated static func place(_ want: CGSize, beside box: NSRect?, in v: NSRect) -> (picture: NSRect, box: NSPoint?) {
        func fitted(_ w: CGFloat, _ h: CGFloat) -> CGSize {
            let k = min(1, w / want.width, h / want.height)
            return CGSize(width: max(min(least.width, w), (want.width * k).rounded()), height: max(min(least.height, h), (want.height * k).rounded()))
        }
        func middle(_ h: CGFloat) -> CGFloat { (v.midY - h / 2).rounded() }
        if let box, box.intersects(v) {
            let room = v.width - box.width - 3 * gap
            if room >= least.width {
                let s = fitted(room, v.height * 0.9), right = v.maxX - box.maxX >= box.minX - v.minX
                let x = right ? min(box.minX, v.maxX - 2 * gap - s.width - box.width) : max(box.minX, v.minX + 2 * gap + s.width)
                return (NSRect(x: right ? x + box.width + gap : x - gap - s.width, y: middle(s.height), width: s.width, height: s.height), NSPoint(x: x, y: box.minY))
            }
        }
        let s = fitted(v.width * 0.9, v.height * 0.9)
        return (NSRect(x: (v.midX - s.width / 2).rounded(), y: middle(s.height), width: s.width, height: s.height), nil)
    }

    /// The picture itself. A drag moves it, a double click goes between the whole picture and its real size.
    private final class Canvas: NSView {
        let image: NSImage
        var twice: (NSPoint) -> Void = { _ in }
        init(_ it: Large, size: CGSize) {
            image = it.image; super.init(frame: NSRect(origin: .zero, size: size))
        }
        required init?(coder: NSCoder) { nil }
        override func draw(_ r: NSRect) { NSGraphicsContext.current?.imageInterpolation = .high; image.draw(in: bounds) }
        override func acceptsFirstMouse(for e: NSEvent?) -> Bool { true }
        private var began = false                       // the first click of the pair was on the picture too, not on what was here before it
        override func mouseDown(with e: NSEvent) { if e.clickCount == 1 { began = true } else if e.clickCount == 2, began { twice(convert(e.locationInWindow, from: nil)) } }
        override func mouseDragged(with e: NSEvent) {
            guard let s = enclosingScrollView else { return }
            let c = s.contentView, k = s.magnification
            c.scroll(to: c.constrainBoundsRect(NSRect(origin: NSPoint(x: c.bounds.minX - e.deltaX / k, y: c.bounds.minY + e.deltaY / k), size: c.bounds.size)).origin); s.reflectScrolledClipView(c)
        }
    }
    /// A picture smaller than the window stands in its middle.
    private final class Middle: NSClipView {
        override func constrainBoundsRect(_ b: NSRect) -> NSRect {
            var r = super.constrainBoundsRect(b)
            guard let d = documentView?.frame else { return r }
            if r.width > d.width { r.origin.x = (d.width - r.width) / 2 }
            if r.height > d.height { r.origin.y = (d.height - r.height) / 2 }
            return r
        }
    }
}

@MainActor final class ViewerState: ObservableObject {
    @Published var percent = 100
    @Published var fits = true
    @Published var note = ""
}
struct ViewerStrip: View {
    @ObservedObject var state: ViewerState
    let saves: Bool, out: () -> Void, into: () -> Void, fit: () -> Void, real: () -> Void, save: () -> Void
    var body: some View {
        HStack(spacing: 8) {
            Button(action: out) { Image(systemName: "minus.magnifyingglass") }.help("Smaller (⌘−)").accessibilityLabel("Zoom out")
            Text("\(state.percent)%").font(.system(size: 11).monospacedDigit()).foregroundStyle(.secondary).frame(width: 42)
            Button(action: into) { Image(systemName: "plus.magnifyingglass") }.help("Larger (⌘+)").accessibilityLabel("Zoom in")
            Button("Fit", action: fit).disabled(state.fits).help("The whole picture (⌘0)")
            Button("100%", action: real).help("Its real size (⌘1)")
            Text(state.note).font(.system(size: 11)).foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle).frame(maxWidth: .infinity, alignment: .trailing)
            if saves { Button(action: save) { Image(systemName: "square.and.arrow.down") }.help("Save in Downloads (⌘S)").accessibilityLabel("Save in Downloads") }
        }.controlSize(.small).padding(.horizontal, 12).frame(maxWidth: .infinity, maxHeight: .infinity).background(Color(nsColor: .windowBackgroundColor))
    }
}
