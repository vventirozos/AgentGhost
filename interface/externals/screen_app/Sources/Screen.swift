import AppKit
import ScreenCaptureKit

/// One picture of the screen, held in memory only.
struct Shot: Identifiable {
    let id = UUID()
    let at: Date
    let app: String
    let title: String
    let jpeg: Data
    let small: [UInt8]          // 160×90 grey, to tell whether anything changed

    let image: NSImage?        // decoded once, for the thumbnails

    init(at: Date, app: String, title: String, jpeg: Data, small: [UInt8]) {
        (self.at, self.app, self.title, self.jpeg, self.small) = (at, app, title, jpeg, small)
        image = NSImage(data: jpeg)
    }
    var dataURL: String { "data:image/jpeg;base64," + jpeg.base64EncodedString() }
    func caption(now: Date) -> String {
        let s = Int(now.timeIntervalSince(at))
        let when = s < 4 ? "now" : s < 90 ? "\(s) s ago" : "\(s / 60) min ago"
        return [when, title.isEmpty ? app : "\(app) — \(title)"].joined(separator: " · ")
    }
}

enum Pixels {
    static let w = 160, h = 90

    static func grey(_ image: CGImage) -> [UInt8] {
        var px = [UInt8](repeating: 0, count: w * h)
        px.withUnsafeMutableBytes { p in
            let c = CGContext(data: p.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w,
                              space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue)
            c?.interpolationQuality = .medium
            c?.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
        }
        return px
    }

    /// The share of the picture that differs.
    static func difference(_ a: [UInt8], _ b: [UInt8]) -> Double {
        guard a.count == b.count, !a.isEmpty else { return 1 }
        var n = 0
        for i in a.indices where abs(Int(a[i]) - Int(b[i])) > 10 { n += 1 }
        return Double(n) / Double(a.count)
    }
    static let changed = 0.00015       // three of the 14,400 cells: one new word is a change, a blinking cursor is not

    static func jpeg(_ image: CGImage, quality: Double = 0.75) -> Data? {
        NSBitmapImageRep(cgImage: image).representation(using: .jpeg, properties: [.compressionFactor: quality])
    }

    /// Never larger than `limit` on its long side, never enlarged.
    static func fit(_ size: CGSize, limit: CGFloat) -> CGSize {
        let k = min(1, limit / max(size.width, size.height, 1))
        return CGSize(width: max(2, (size.width * k).rounded()), height: max(2, (size.height * k).rounded()))
    }
}

/// The last minutes of the screen: kept while something changes, oldest dropped, gone when the app quits.
struct Recent {
    static let keepSeconds: TimeInterval = 300
    static let keepCount = 60
    private(set) var shots: [Shot] = []

    mutating func add(_ s: Shot) {
        shots.append(s)
        expire(s.at)
        if shots.count > Recent.keepCount { shots.removeFirst(shots.count - Recent.keepCount) }
    }
    mutating func expire(_ now: Date) { shots.removeAll { now.timeIntervalSince($0.at) > Recent.keepSeconds } }
    mutating func clear() { shots.removeAll() }

    /// Up to `n` earlier pictures that differ from each other, spread over the time kept, oldest first.
    func pick(_ n: Int, now: Date, since: Date? = nil) -> [Shot] {
        var seen: [Shot] = []
        for s in shots where (since.map { s.at > $0 } ?? true) && now.timeIntervalSince(s.at) <= Recent.keepSeconds && now.timeIntervalSince(s.at) >= 2 {
            if let l = seen.last, Pixels.difference(l.small, s.small) < 0.02 { seen[seen.count - 1] = s } else { seen.append(s) }
        }
        guard n > 0, seen.count > n else { return n > 0 ? seen : [] }
        if n == 1 { return [seen[seen.count - 1]] }
        return (0..<n).map { seen[Int((Double($0) * Double(seen.count - 1) / Double(n - 1)).rounded())] }
    }
}

enum ScreenError: LocalizedError {
    case noPermission, hidden(String), nothing, unsettled, slow
    var errorDescription: String? {
        switch self {
        case .noPermission: return "Ghost Screen may not see the screen yet. Allow it in System Settings → Privacy & Security → Screen & System Audio Recording, then open the app again."
        case .hidden(let a): return "\(a) is on your never-capture list, so no picture of it was taken."
        case .unsettled: return "The windows kept changing while the picture was taken. Ask again."
        case .slow: return "macOS did not deliver a picture of the screen. Ask again."
        case .nothing: return "There is no window to look at."
        }
    }
}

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

@MainActor
final class Watcher {
    var recent = Recent()
    /// Goes up whenever what was seen must be forgotten: a picture begun before that is thrown away.
    private(set) var epoch = 0
    var onForget: () -> Void = {}
    private var timer: Timer?
    private var busy = false
    private var allowed = false
    private var lastSmall: [UInt8] = []
    private(set) var locked = false
    static let everySeconds: TimeInterval = 3
    nonisolated static let mine = ProcessInfo.processInfo.processIdentifier

    func start() {
        timer = Timer.scheduledTimer(withTimeInterval: Watcher.everySeconds, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated { self?.tick() }
        }
        let c = DistributedNotificationCenter.default()
        c.addObserver(forName: .init("com.apple.screenIsLocked"), object: nil, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated { self?.locked = true; self?.forget() }
        }
        c.addObserver(forName: .init("com.apple.screenIsUnlocked"), object: nil, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated { self?.locked = false }
        }
    }

    static var nobodyThere: Bool { CGEventSource.secondsSinceLastEventType(.combinedSessionState, eventType: CGEventType(rawValue: ~0)!) >= 60 }

    func forget() { epoch += 1; recent.clear(); lastSmall = []; onForget() }

    private func tick() {
        recent.expire(Date())
        let may = CGPreflightScreenCaptureAccess()
        if allowed && !may { forget() }                  // taken back while running
        allowed = may
        guard !Settings.paused, !locked, Settings.sendRecent, !busy, CGPreflightScreenCaptureAccess() else { return }
        // nobody at the keyboard: nothing to remember
        guard !Watcher.nobodyThere else { return }
        busy = true
        let begun = epoch
        Task {
            defer { busy = false }
            guard let front = Watcher.front(), let probe = try? await Watcher.display(holding: front, limit: CGFloat(Pixels.w * 2)) else { return }
            let small = Pixels.grey(probe.image)
            guard Pixels.difference(small, lastSmall) > Pixels.changed else { return }
            guard let full = try? await Watcher.display(holding: front, limit: 1280), let j = Pixels.jpeg(full.image) else { return }
            guard epoch == begun else { return }
            lastSmall = small
            let hidden = full.without.contains(front.pid) || Hidden.window(front, among: Watcher.windows())
            recent.add(Shot(at: Date(), app: hidden ? "Screen" : front.app, title: hidden ? "" : front.title, jpeg: j, small: small))
        }
    }

    // MARK: what is on the screen

    nonisolated static func windows() -> [Win] {
        let list = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] ?? []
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

    /// The display the window is on, without the hidden apps and ourselves. The windows are listed again after the
    /// picture: one that opened or changed its title meanwhile and was not left out spoils it.
    /// `without` are the apps left out: a caption must not name one of them.
    static func display(holding f: Win, limit: CGFloat) async throws -> (image: CGImage, without: Set<pid_t>) {
        for _ in 0..<3 {
            // every window of every Space: an app that is slid into view during the picture is left out too
            let c = try await content(onScreen: false)
            func shared(_ d: SCDisplay) -> CGFloat { let r = d.frame.intersection(f.frame); return r.isNull ? 0 : r.width * r.height }
            guard let d = c.displays.max(by: { shared($0) < shared($1) }) else { throw ScreenError.nothing }
            var out = Hidden.pids(windows()).union([mine])
            for w in c.windows { if let a = w.owningApplication, Settings.isHidden(bundle: a.bundleIdentifier, title: w.title) { out.insert(a.processID) } }
            let filter = SCContentFilter(display: d, excludingApplications: c.applications.filter { out.contains($0.processID) }, exceptingWindows: [])
            let left = Set(c.applications.map(\.processID)).intersection(out)
            let k = CGFloat(filter.pointPixelScale)
            let image = try await capture(filter, Pixels.fit(CGSize(width: d.frame.width * k, height: d.frame.height * k), limit: limit))
            try await Task.sleep(for: .milliseconds(120))        // a title follows its page a moment later
            // (our own windows are not asked for here: they are left out by the filter and marked not to be shared)
            if Hidden.pids(windows()).subtracting([mine]).isSubset(of: left) { return (image, out) }
        }
        throw ScreenError.unsettled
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

    static func capture(_ filter: SCContentFilter, _ size: CGSize, children: Bool = true) async throws -> CGImage {
        let c = SCStreamConfiguration()
        c.width = Int(size.width); c.height = Int(size.height)
        c.showsCursor = false
        c.ignoreShadowsSingleWindow = true
        c.includeChildWindows = children
        return try await within(10) { try await SCScreenshotManager.captureImage(contentFilter: filter, configuration: c) }
    }

    /// The picture for a question: the front window in full detail, or the whole screen.
    func now(wholeScreen: Bool = Settings.wholeScreen) async throws -> Shot {
        guard CGPreflightScreenCaptureAccess() else { throw ScreenError.noPermission }
        let begun = epoch
        for _ in 0..<3 {
            let before = Watcher.windows()
            guard let f = Watcher.front(before) else { throw ScreenError.nothing }
            if Hidden.window(f, among: before) { throw ScreenError.hidden(f.app) }
            let image: CGImage, kids = !Hidden.pids(before).contains(f.pid)
            if wholeScreen {
                let d = try await Watcher.display(holding: f, limit: 1920)
                if d.without.contains(f.pid) { throw ScreenError.hidden(f.app) }      // it would be a picture without it
                image = d.image
            } else {
                let c = try await Watcher.content(onScreen: true)
                guard let w = c.windows.first(where: { $0.windowID == f.id }) else { continue }     // it just closed
                let filter = SCContentFilter(desktopIndependentWindow: w)
                let k = CGFloat(filter.pointPixelScale)
                image = try await Watcher.capture(filter, Pixels.fit(CGSize(width: w.frame.width * k, height: w.frame.height * k), limit: 1920),
                                                  children: kids)     // a pop-up of its hidden window
                try await Task.sleep(for: .milliseconds(120))
            }
            let after = Watcher.windows()
            guard epoch == begun else { throw ScreenError.unsettled }
            guard let g = after.first(where: { $0.id == f.id }), g.title == f.title else { continue }  // another page by now
            if !wholeScreen, kids, Hidden.pids(after).contains(f.pid) { continue }      // one opened while we looked
            if Hidden.window(g, among: after) { throw ScreenError.hidden(g.app) }
            guard let j = Pixels.jpeg(image, quality: 0.8) else { throw ScreenError.nothing }
            return Shot(at: Date(), app: f.app, title: f.title, jpeg: j, small: Pixels.grey(image))
        }
        throw ScreenError.unsettled
    }
}
