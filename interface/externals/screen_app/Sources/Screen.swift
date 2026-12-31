import AppKit
import ScreenCaptureKit

/// One picture of the screen, held in memory only.
struct Shot: Identifiable {
    let id = UUID()
    let at: Date
    let app: String
    let title: String
    let jpeg: Data
    var whole = false           // the whole display, with that window in front
    var area = false            // a part of the screen the owner marked
    var place: Place?           // where that was on the screen, to point at something in it
    var lines: Task<[Words.Line], Never>?      // its text, read in full size while the model works; it goes with the picture
    var shrunk = false          // the model got it much smaller than it was

    let image: NSImage?        // decoded once, for the thumbnails
    /// What the model gets when the picture is wide: the same with an empty strip below, `tall` times as high.
    private(set) var sent: Data?, tall = 1.0
    mutating func extend(_ i: CGImage, quality: Double) { if let t = Pixels.taller(i), let j = Pixels.jpeg(t, quality: quality) { sent = j; tall = Double(t.height) / Double(i.height) } }

    init(at: Date, app: String, title: String, jpeg: Data, whole: Bool = false, area: Bool = false, place: Place? = nil) {
        (self.at, self.app, self.title, self.jpeg, self.whole, self.area, self.place) = (at, app, title, jpeg, whole, area, place)
        image = NSImage(data: jpeg)
    }
    var dataURL: String { "data:image/jpeg;base64," + (sent ?? jpeg).base64EncodedString() }
    func caption(now: Date) -> String {
        let s = Int(now.timeIntervalSince(at))
        let when = s < 4 ? "now" : s < 90 ? "\(s) s ago" : "\(s / 60) min ago"
        let what = title.isEmpty ? app : "\(app) — \(title)"
        let screen = title.isEmpty ? "whole screen" : "whole screen (\(title))"
        return [when, area ? "an area of the screen" : !whole ? what : app == "Screen" ? screen : "whole screen, \(what) in front"].joined(separator: " · ")
    }
}

enum Pixels {
    static func jpeg(_ image: CGImage, quality: Double = 0.75) -> Data? {
        NSBitmapImageRep(cgImage: image).representation(using: .jpeg, properties: [.compressionFactor: quality])
    }

    static func smaller(_ i: CGImage) -> CGImage {
        let s = fit(CGSize(width: i.width, height: i.height))
        guard Int(s.width) < i.width, let c = CGContext(data: nil, width: Int(s.width), height: Int(s.height), bitsPerComponent: 8, bytesPerRow: 0, space: i.colorSpace.flatMap { $0.model == .rgb ? $0 : nil } ?? CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return i }
        c.interpolationQuality = .high; c.draw(i, in: CGRect(origin: .zero, size: CGSize(width: Int(s.width), height: Int(s.height))))
        return c.makeImage() ?? i
    }
    /// The picture a question is about: as many pixels as the model reads (4,096 tokens of 28 × 28), never enlarged.
    static let budget: CGFloat = 3_100_000
    /// In a wide picture the model aims too far to the right, near the middle by up to 4 % of the width. With an empty
    /// strip below, until it is 16:10, that is gone (§5BZ: eight dots at random places, 29 → 0.2 and 9 → 0.5 thousandths).
    static let widest: CGFloat = 1.6, narrowest: CGFloat = 3
    /// How high it is with the strip. (A marked line of text, say 10:1, goes as it is: it would be made far too small.)
    private static func full(_ s: CGSize) -> CGFloat { s.width > s.height * narrowest ? s.height : max(s.height, s.width / widest) }
    static func taller(_ i: CGImage) -> CGImage? {
        let h = Int(full(CGSize(width: i.width, height: i.height)).rounded())
        guard h > i.height, let c = CGContext(data: nil, width: i.width, height: h, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return nil }
        c.setFillColor(CGColor(red: 0, green: 0, blue: 0, alpha: 1)); c.fill(CGRect(x: 0, y: 0, width: i.width, height: h))
        c.draw(i, in: CGRect(x: 0, y: h - i.height, width: i.width, height: i.height))
        return c.makeImage()
    }
    static func fit(_ size: CGSize, pixels: CGFloat = budget) -> CGSize {
        let k = min(1, (pixels / max(size.width * full(size), 1)).squareRoot())
        return CGSize(width: max(2, (size.width * k).rounded(.down)), height: max(2, (size.height * k).rounded(.down)))
    }
}

enum ScreenError: LocalizedError {
    case noPermission, hidden(String, String), nothing, unsettled, slow, gone, locked
    /// Why the window is left out, in words the owner can act on.
    static func hiding(_ w: Win) -> ScreenError {
        if Settings.isHidden(bundle: w.bundle, title: nil) { return .hidden(w.app, "it is on your never-capture list") }
        if let word = Settings.hiddenWord(w.title) { return .hidden(w.app, "its window title contains “\(word)” (Settings → Never capture windows titled)") }
        return .hidden(w.app, "another of its windows must not be captured")
    }
    var errorDescription: String? {
        switch self {
        case .noPermission: return "Ghost AI may not see the screen yet. Allow it in System Settings → Privacy & Security → Screen & System Audio Recording, then open the app again."
        case .hidden(let a, let why): return "No picture of \(a) was taken: \(why)."
        case .unsettled: return "The windows kept changing while the picture was taken. Ask again."
        case .slow: return "macOS did not deliver a picture of the screen. Ask again."
        case .nothing: return "There is no window to look at."
        case .locked: return "The Mac is locked: no picture was taken."
        case .gone: return "The window you chose is closed or hidden now. It is back to the window in front."
        }
    }
    /// The same, to be read aloud.
    var spoken: String {
        switch self {
        case .noPermission: return "I may not see the screen yet. Allow it in System Settings."
        case .hidden(let a, _): return "I did not look: \(a) must not be captured."
        default: return errorDescription ?? ""
        }
    }
}

/// What a question is about.
enum Target: Equatable { case front, window(CGWindowID), display(CGDirectDisplayID) }

/// One window on the screen, as the window server lists it.
struct Win: Equatable {
    let id: CGWindowID, pid: pid_t, layer: Int
    let app: String, bundle: String, title: String
    let frame: CGRect
}

/// Who must not be in a picture. Whole apps, not single windows: an app with one window hidden by its title (a bank
/// in a browser) is left out altogether, because its sheets and pop-ups have no title of their own.
enum Hidden {
    static func pids(_ windows: [Win], rule: (String, String) -> Bool = { Settings.isHidden(bundle: $0, title: $1) }) -> Set<pid_t> {
        Set(windows.filter { rule($0.bundle, $0.title) }.map(\.pid))
    }
    /// A question is about one window, so the rule is narrower there: another window of that app (the news beside the
    /// bank) may be shown alone, without its child windows. It is not hidden, and it is not the untitled child of one that is.
    static func window(_ w: Win, among all: [Win], rule: (String, String) -> Bool = { Settings.isHidden(bundle: $0, title: $1) }) -> Bool {
        rule(w.bundle, w.title) || (w.title.isEmpty && pids(all, rule: rule).contains(w.pid))
    }
}

/// Takes a picture when it is asked for one, never by itself.
@MainActor
final class Watcher {
    /// Goes up whenever what was seen must be forgotten: a picture begun before that is thrown away.
    private(set) var epoch = 0
    var onForget: [() -> Void] = []
    private(set) var locked = false
    nonisolated static let mine = ProcessInfo.processInfo.processIdentifier

    func start() {
        let c = DistributedNotificationCenter.default()
        c.addObserver(forName: .init("com.apple.screenIsLocked"), object: nil, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated { self?.locked = true; self?.forget() }
        }
        c.addObserver(forName: .init("com.apple.screenIsUnlocked"), object: nil, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated { self?.locked = false }
        }
    }

    /// As the system says it: the app may have been started while the Mac was locked.
    static var sessionLocked: Bool { (CGSessionCopyCurrentDictionary() as? [String: Any])?["CGSSessionScreenIsLocked"] as? Bool ?? false }
    static var nobodyThere: Bool { CGEventSource.secondsSinceLastEventType(.combinedSessionState, eventType: CGEventType(rawValue: ~0)!) >= 60 }

    func lockForCheck() { locked = true }
    func forget() { epoch += 1; for f in onForget { f() } }

    // MARK: what is on the screen

    /// `everywhere`: other Spaces and minimised windows too, for a window chosen from the menu.
    nonisolated static func windows(everywhere: Bool = false) -> [Win] {
        let list = CGWindowListCopyWindowInfo(everywhere ? [.optionAll, .excludeDesktopElements] : [.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] ?? []
        return list.compactMap { w in
            guard let pid = w[kCGWindowOwnerPID as String] as? pid_t, let id = w[kCGWindowNumber as String] as? CGWindowID,
                  (w[kCGWindowAlpha as String] as? Double ?? 1) > 0.05,
                  let b = w[kCGWindowBounds as String] as? NSDictionary, let r = CGRect(dictionaryRepresentation: b) else { return nil }
            let app = NSRunningApplication(processIdentifier: pid)
            return Win(id: id, pid: pid, layer: w[kCGWindowLayer as String] as? Int ?? 0,
                       app: app?.localizedName ?? (w[kCGWindowOwnerName as String] as? String ?? "App"), bundle: app?.bundleIdentifier ?? "",
                       title: w[kCGWindowName as String] as? String ?? "", frame: r)
        }
    }

    /// The frontmost ordinary window that is not ours.
    nonisolated static func front(_ all: [Win] = windows()) -> Win? {
        all.first { $0.layer == 0 && $0.pid != mine && $0.frame.width > 120 && $0.frame.height > 80 }
    }

    /// The display the window is on, without the hidden apps and ourselves.
    /// `without` are the apps left out: a caption must not name one of them.
    static func display(holding f: Win, full: Bool = false) async throws -> (image: CGImage, without: Set<pid_t>, frame: CGRect) {
        var frame = CGRect.null
        let p = try await picture(of: { c in
            func shared(_ d: SCDisplay) -> CGFloat { let r = d.frame.intersection(f.frame); return r.isNull ? 0 : r.width * r.height }
            let d = c.displays.max(by: { shared($0) < shared($1) })
            frame = d?.frame ?? .null
            return d
        }, fit: { full ? $0 : Pixels.fit($0) })
        return (p.image, p.without, frame)
    }

    /// A display, or an area of one (in its own points, from the top left), without the hidden apps and ourselves.
    /// The windows are listed again after the picture: one that opened or changed its title meanwhile and was not left
    /// out spoils it.
    static func picture(of pick: (SCShareableContent) -> SCDisplay?, area: CGRect? = nil,
                        fit: (CGSize) -> CGSize) async throws -> (image: CGImage, without: Set<pid_t>) {
        for _ in 0..<3 {
            // every window of every Space: an app that is slid into view during the picture is left out too
            let c = try await content(onScreen: false)
            guard let d = pick(c) else { throw ScreenError.nothing }
            var out = Hidden.pids(windows()).union([mine])
            for w in c.windows { if let a = w.owningApplication, Settings.isHidden(bundle: a.bundleIdentifier, title: w.title) { out.insert(a.processID) } }
            let filter = SCContentFilter(display: d, excludingApplications: c.applications.filter { out.contains($0.processID) }, exceptingWindows: [])
            let left = Set(c.applications.map(\.processID)).intersection(out)
            let k = CGFloat(filter.pointPixelScale)
            let part = area.map { $0.intersection(CGRect(x: 0, y: 0, width: d.frame.width, height: d.frame.height)) }
            if let part, part.isNull || part.width < 4 || part.height < 4 { throw ScreenError.nothing }
            let pts = part?.size ?? CGSize(width: d.frame.width, height: d.frame.height)
            let image = try await capture(filter, fit(CGSize(width: pts.width * k, height: pts.height * k)), source: part)
            try await Task.sleep(for: .milliseconds(120))        // a title follows its page a moment later
            // (our own windows are not asked for here: they are left out by the filter, also while the menu's switch shows them in screenshots)
            if Hidden.pids(windows()).subtracting([mine]).isSubset(of: left) { return (image, out) }
        }
        throw ScreenError.unsettled
    }

    /// The displays by name, for choosing one.
    static func displays() -> [(id: CGDirectDisplayID, name: String)] {
        NSScreen.screens.compactMap { s in (s.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber).map { (CGDirectDisplayID($0.uint32Value), s.localizedName) } }
    }
    /// Windows that may be asked about, for choosing one: never the hidden ones, nor their titles.
    static func choices(_ all: [Win] = windows()) -> [Win] {
        var seen = Set<CGWindowID>()
        return all.filter { $0.layer == 0 && $0.pid != mine && $0.frame.width > 120 && $0.frame.height > 80 && !Hidden.window($0, among: all) && seen.insert($0.id).inserted }
    }

    private final class Once { var open = true; var stop: (() -> Void)? }
    /// ScreenCaptureKit has no time limit of its own: a call that never answers would block every later question.
    static func within<T: Sendable>(_ seconds: Double, _ work: @escaping @Sendable () async throws -> T) async throws -> T {
        let once = Once()
        return try await withTaskCancellationHandler {
          try await withCheckedThrowingContinuation { k in
            guard !Task.isCancelled else { k.resume(throwing: CancellationError()); return }
            once.stop = { if once.open { once.open = false; k.resume(throwing: CancellationError()) } }
            Task { @MainActor in
                let r: Result<T, Error>
                do { r = .success(try await work()) } catch { r = .failure(error) }
                if once.open { once.open = false; k.resume(with: r) }
            }
            Task { @MainActor in
                try? await Task.sleep(for: .seconds(seconds))
                if once.open { once.open = false; k.resume(throwing: ScreenError.slow) }
            }
          }
        } onCancel: { Task { @MainActor in once.stop?() } }
    }
    static func content(onScreen: Bool) async throws -> SCShareableContent {
        try await within(10) { try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: onScreen) }
    }

    static func capture(_ filter: SCContentFilter, _ size: CGSize, children: Bool = true, source: CGRect? = nil) async throws -> CGImage {
        let c = SCStreamConfiguration()
        c.width = Int(size.width); c.height = Int(size.height)
        if let source { c.sourceRect = source }
        c.showsCursor = false
        c.ignoreShadowsSingleWindow = true
        c.includeChildWindows = children
        return try await within(10) { try await SCScreenshotManager.captureImage(contentFilter: filter, configuration: c) }
    }

    /// The picture for a question: the front window in full detail, or the whole screen.
    /// `read`: for a question. It is taken in full size, its text is read, and the model gets it smaller.
    func now(wholeScreen: Bool = Settings.wholeScreen, target: Target = .front, read: Bool = false) async throws -> Shot {
        func made(_ i: CGImage, _ s: (Data) -> Shot) throws -> Shot {
            let m = read ? Pixels.smaller(i) : i
            guard let j = Pixels.jpeg(m, quality: 0.8) else { throw ScreenError.nothing }
            var x = s(j); if read { x.extend(m, quality: 0.8); let big = Double(i.width * i.height) > Double(m.width * m.height) * 1.8; x.shrunk = big; x.lines = Task { await Words.read(i, well: big) } }
            return x
        }
        func fit(_ s: CGSize) -> CGSize { read ? s : Pixels.fit(s) }
        guard !locked, !Watcher.sessionLocked else { throw ScreenError.locked }       // (a voice can ask at a locked Mac)
        guard CGPreflightScreenCaptureAccess() else { throw ScreenError.noPermission }
        let begun = epoch
        if case .display(let id) = target {
            let p = try await Watcher.picture(of: { $0.displays.first { $0.displayID == id } }, fit: fit)
            guard epoch == begun else { throw ScreenError.unsettled }
            let name = Watcher.displays().count > 1 ? Watcher.displays().first { $0.id == id }?.name ?? "" : ""
            return try made(p.image) { Shot(at: Date(), app: "Screen", title: name, jpeg: $0, whole: true, place: Place(frame: CGDisplayBounds(id))) }
        }
        let whole = wholeScreen && target == .front, chosenOne = target != .front
        for attempt in 0..<3 {
            let before = Watcher.windows(everywhere: chosenOne)
            let chosen: Win?
            if case .window(let id) = target { chosen = before.first { $0.id == id }; if chosen == nil { throw ScreenError.gone } }
            else { chosen = Watcher.front(before) }
            guard let f = chosen else { throw ScreenError.nothing }
            if Hidden.window(f, among: before) { throw target == .front ? ScreenError.hiding(f) : ScreenError.gone }
            let image: CGImage, place: Place, kids = !Hidden.pids(before).contains(f.pid)
            if whole {
                let d = try await Watcher.display(holding: f, full: read)
                if d.without.contains(f.pid) { throw ScreenError.hidden(f.app, "another of its windows must not be captured") }      // it would be a picture without it
                image = d.image; place = Place(frame: d.frame)
            } else {
                // every Space: a window chosen from the list may be behind others, on another display or another Space
                let c = try await Watcher.content(onScreen: !chosenOne)
                guard let w = c.windows.first(where: { $0.windowID == f.id }) else { if target == .front { continue }; throw ScreenError.gone }
                let filter = SCContentFilter(desktopIndependentWindow: w)
                let k = CGFloat(filter.pointPixelScale)
                image = try await Watcher.capture(filter, fit(CGSize(width: w.frame.width * k, height: w.frame.height * k)),
                                                  children: kids)     // a pop-up of its hidden window
                place = Place(frame: w.frame, window: f.id)
                try await Task.sleep(for: .milliseconds(120))
            }
            let after = Watcher.windows(everywhere: chosenOne)
            guard epoch == begun else { throw ScreenError.unsettled }
            guard let g = after.first(where: { $0.id == f.id }) else { if target == .front { continue }; throw ScreenError.gone }
            // another page by now; a title that never stands still (a spinner in a terminal) is taken on the last try
            let settled = g.title == f.title
            if !settled && attempt < 2 { continue }
            if !whole, kids, Hidden.pids(after).contains(f.pid) { continue }      // one opened while we looked
            if Hidden.window(g, among: after) { throw target == .front ? ScreenError.hiding(g) : ScreenError.gone }
            return try made(image) { Shot(at: Date(), app: f.app, title: settled ? f.title : "", jpeg: $0, whole: whole, place: place) }
        }
        throw ScreenError.unsettled
    }

    /// An area the owner marked, in global points from the top left of the main display.
    func area(_ r: CGRect, on id: CGDirectDisplayID) async throws -> Shot {
        guard CGPreflightScreenCaptureAccess() else { throw ScreenError.noPermission }
        let begun = epoch
        let o = CGDisplayBounds(id).origin                  // the same coordinates as the window list's
        let part = r.offsetBy(dx: -o.x, dy: -o.y)
        let q = try await Watcher.picture(of: { $0.displays.first { $0.displayID == id } }, area: part, fit: { Pixels.fit($0) })
        guard epoch == begun else { throw ScreenError.unsettled }
        guard let j = Pixels.jpeg(q.image, quality: 0.85) else { throw ScreenError.nothing }
        var s = Shot(at: Date(), app: "Screen", title: "", jpeg: j, area: true, place: Place(frame: r))
        s.extend(q.image, quality: 0.85)
        return s
    }
}
