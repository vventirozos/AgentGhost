import AppKit
import SwiftUI

/// "Where do I click?": the answer may end with a line `[point: x, y, label]`, in thousandths of the picture. The app
/// takes the line out of the text and draws a ring at that place. Asked for several things, it has one after each sentence. It only shows: the click stays the owner's.
struct Point: Equatable {
    let x: Double, y: Double            // 0 to 1, from the top left of the picture
    let label: String
    var asked = ""                      // the word the question itself names
    var row = ""                        // the line of text it stands in: tells one "error" in a log from another
    var told = ""                       // what the reply says before it: while that is read aloud, this place is shown
    static let most = 10

    /// Asked with every question that has a picture (this wording was measured, with the pictures of §5BO and §5BQ: change it only with a new measurement).
    static let request = "\n\n(My app can draw a circle on my screen. If the answer is a place in this picture, end your reply with one line: "
        + "[point: x, y, label] where x and y are the middle of that place, from 0 to 1000 of the picture's width and height, and label is at most four words. "
        + "Only if I ask you to point at or show several things, write such a line right after the sentence about each of them instead, at most ten. "
        + "If the answer is not a place in the picture, leave that line out. Do not mention the line.)"
    /// And with a screen that had to be made much smaller, where its aim is no use: which text it means, for this Mac to find.
    /// (Not with every picture: on small windows it drew rings nobody asked for, 2 of 12.)
    static let text = "\n(When the place is a word or a line of text, label is that text exactly as written, followed by | and the whole line it stands in.)"

    private static let line = #/(?:^[ \t>*`]*|[ \t`]*)\[point:(?<inside>(?:(?!\[point:)[^\n])*)\][ \t.*`]*(?=\n|$|[^\n]*\[point:)/#.ignoresCase().anchorsMatchLineEndings()

    /// "Point to the word error": which word, when the question says it itself.
    static func word(_ question: String) -> String {
        guard let m = question.firstMatch(of: #/\bpoint (?:to|at|add) (?:the |a )?word,? ["“”'‘’]*(?<w>[\p{L}\p{N}][\p{L}\p{N}._-]*)/#.ignoresCase()) else { return "" }
        let w = m.w.lowercased().trimmingCharacters(in: CharacterSet(charactersIn: "._-"))
        return ["in", "on", "at", "of", "for", "that", "which", "with", "under", "above", "below", "next", "before", "after", "where", "you", "i", "it", "to", "from"].contains(w) ? "" : w
    }
    /// The last place named in a reply.
    static func find(_ reply: String) -> Point? { all(reply).last.map { var p = $0; p.told = ""; return p } }
    /// All of them, in the reply's order.
    static func all(_ reply: String) -> [Point] {
        var from = reply.startIndex, out: [Point] = []
        for m in reply.matches(of: line) {
            let p = m.inside.split(separator: ",", maxSplits: 2, omittingEmptySubsequences: false).map { $0.trimmingCharacters(in: .whitespaces) }
            guard p.count >= 2, let x = Double(p[0]), let y = Double(p[1]), (0...1000).contains(x), (0...1000).contains(y) else { continue }
            let marks = CharacterSet(charactersIn: "\"“”' "), t = (p.count > 2 ? p[2] : "").split(separator: "|", maxSplits: 1, omittingEmptySubsequences: false).map { $0.trimmingCharacters(in: marks) }
            out.append(Point(x: x / 1000, y: y / 1000, label: String((t.first ?? "").prefix(300)), row: t.count > 1 ? String(t[1].prefix(300)) : "", told: String(reply[from..<m.range.lowerBound])))
            from = m.range.upperBound
            if out.count == most { break }
        }
        return out
    }
    private static func letters(_ s: String) -> String { String(String.UnicodeScalarView(s.lowercased().unicodeScalars.filter { CharacterSet.alphanumerics.contains($0) })) }
    /// The places a piece of the reading is about (it may hold two short sentences), looked for behind `from` letters
    /// first: two places may be told in the same words. And where it ends.
    static func during(_ read: String, _ places: [Point], from: Int = 0) -> (ClosedRange<Int>, end: Int)? {
        let want = letters(read); guard !want.isEmpty else { return nil }
        var all = "", ends: [Int] = []
        for p in places { all += letters(p.told); ends.append(all.count) }
        guard let r = all.range(of: want, range: all.index(all.startIndex, offsetBy: min(from, all.count))..<all.endIndex) ?? all.range(of: want) else { return nil }
        let a = all.distance(from: all.startIndex, to: r.lowerBound), b = all.distance(from: all.startIndex, to: r.upperBound)
        guard let i = ends.firstIndex(where: { $0 > a }), let k = ends.firstIndex(where: { $0 >= b }) else { return nil }
        return (i...max(i, ends.lastIndex { $0 == ends[k] } ?? k), b)       // (two places after one sentence belong to it both)
    }
    /// The reply without the line, also while it is still being written.
    static func without(_ reply: String) -> String {
        var t = reply.replacing(line) { m in m.range.upperBound < reply.endIndex && reply[m.range.upperBound] != "\n" ? " " : "" }      // (two on one line: a space stays)
        // (the line of a log it copies may hold brackets of its own)
        if let r = t.range(of: "[point:", options: [.backwards, .caseInsensitive]), !t[r.lowerBound...].contains("\n") { t = String(t[..<r.lowerBound]) }
        if let r = t.range(of: "[", options: .backwards), !t[r.lowerBound...].contains("\n") {
            let tail = t[r.lowerBound...].lowercased()
            if "[point:".hasPrefix(tail) { t = String(t[..<r.lowerBound]) }
        }
        guard t != reply else { return reply }
        while let c = t.last, c.isWhitespace { t.removeLast() }
        return t
    }
    /// The same while it is written, for the voice, which only ever takes what is added: without the marks and spaces at
    /// the end, which go when a place line turns out to follow them.
    static func soFar(_ reply: String) -> String {
        var t = without(reply)
        while let c = t.last, c.isWhitespace || "*>`".contains(c) { t.removeLast() }
        return t
    }
}

/// Which of several places is shown now.
struct Tour {
    static let each: TimeInterval = 4       // when nothing is read
    static let shared: TimeInterval = 1.5   // when one piece of the reading tells of several
    let places: [Point]
    private(set) var at = -1
    private var since = Date.distantPast
    private var heard = -1, words = "", end = 0, part: (ClosedRange<Int>, end: Int)?
    init(_ p: [Point]) { places = p }
    var over: Bool { at >= places.count - 1 }
    /// The place to show now, if it is another one. `reading`: what is read aloud; nil when nothing is.
    /// `clip` counts what was read: the same words again are the next place's.
    mutating func next(reading: String?, clip: Int = 0, now: Date) -> Int? {
        guard !over else { return nil }
        if at < 0, places.count == 1 { at = 0; return 0 }
        let rested = now.timeIntervalSince(since) >= Tour.each
        guard let reading else { if at < 0 || rested { at += 1; return at }; return nil }
        if clip != heard || reading != words { (heard, words) = (clip, reading); part = Point.during(reading, places, from: end); end = part?.end ?? end }
        guard let r = part?.0 else { return nil }                                // (not begun, or words of its own)
        if r.lowerBound > at { at = r.lowerBound; return at }
        if r.upperBound > at, now.timeIntervalSince(since) >= Tour.shared { at += 1; return at }
        return nil
    }
    /// Its ring is drawn: the time it stays counts from here.
    mutating func shown(_ now: Date) { since = now }
}

/// Where on the screen a picture was taken, in the window list's points (from the top left of the main display).
struct Place: Equatable {
    var frame: CGRect
    var window: CGWindowID?             // a picture of one window: it may have moved since
}

/// Does a place still look as it did in the picture? A strip around it is compared, wide enough to tell the rows of a
/// table apart, and it is also tried higher and lower: when it fits better there, the page has scrolled.
/// Measured on a crowded table: 165 of 165 unchanged places kept (also with a button lit up), 0 of 264 scrolled ones.
enum Patch {
    static let size = CGSize(width: 480, height: 160)           // points
    static let reach: CGFloat = 60                              // points it is tried up and down
    static let alike = 0.94
    static let corner: CGFloat = 14
    /// The part of `frame` around `p` that is compared, inside the frame.
    static func around(_ p: CGPoint, in frame: CGRect) -> CGRect {
        let w = min(size.width, frame.width), h = min(size.height, frame.height)
        return CGRect(x: min(max(p.x - w / 2, frame.minX), frame.maxX - w), y: min(max(p.y - h / 2, frame.minY), frame.maxY - h), width: w, height: h)
    }
    /// A part of a picture (in fractions of it, from the top left) as `w` × `h` colour samples, row by row from the top.
    static func samples(_ image: CGImage, _ part: CGRect, _ w: Int, _ h: Int) -> [Double] {
        var px = [UInt8](repeating: 0, count: w * h * 4)
        px.withUnsafeMutableBytes { b in
            guard let c = CGContext(data: b.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                    bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return }
            c.interpolationQuality = .high
            let W = CGFloat(w) / part.width, H = CGFloat(h) / part.height         // (drawn whole: cutting it out first rounds to pixels)
            c.draw(image, in: CGRect(x: -part.minX * W, y: -(1 - part.maxY) * H, width: W, height: H))
        }
        var out = [Double](); out.reserveCapacity(w * h * 3)
        for i in stride(from: 0, to: px.count, by: 4) { out.append(Double(px[i])); out.append(Double(px[i + 1])); out.append(Double(px[i + 2])) }
        return out
    }
    /// 1: the same but for brightness; 0: nothing in common.
    static func likeness(_ a: ArraySlice<Double>, _ b: ArraySlice<Double>) -> Double {
        let n = Double(a.count), ma = a.reduce(0, +) / n, mb = b.reduce(0, +) / n
        var aa = 0.0, bb = 0.0, ab = 0.0
        for (x, y) in zip(a, b) { let u = x - ma, v = y - mb; aa += u * u; bb += v * v; ab += u * v }
        if aa / n < 9, bb / n < 9 { return abs(ma - mb) < 12 ? 1 : 0 }            // both plain: the colour decides
        return aa > 0 && bb > 0 && abs(ma - mb) < 40 ? ab / (aa * bb).squareRoot() : 0
    }
    /// `part` of the picture against the screen now, of which `now` shows `strip` with some more above and below
    /// (`shown`); both in points.
    static func same(_ then: CGImage, _ part: CGRect, now: CGImage, strip: CGRect, shown: CGRect) -> Bool {
        let w = max(4, Int(strip.width / 2.5)), h = max(4, Int(strip.height / 2.5)), rows = Int(strip.height), all = Int(shown.height), top = Int((strip.minY - shown.minY).rounded())
        let x = (strip.minX - shown.minX) / shown.width, wide = strip.width / shown.width
        let at = CGRect(x: x, y: (strip.minY - shown.minY) / shown.height, width: wide, height: strip.height / shown.height)
        guard likeness(samples(then, part, w, h)[...], samples(now, at, w, h)[...]) >= alike else { return false }
        let a = samples(then, part, w, rows), b = samples(now, CGRect(x: x, y: 0, width: wide, height: 1), w, all), row = w * 3
        var near = 0.0, far = 0.0
        for y in 0...max(0, all - rows) {
            let d = abs(y - top); if d == 2 || d == 3 { continue }
            let l = likeness(a[...], b[(y * row)..<((y + rows) * row)])
            if d < 2 { near = max(near, l) } else { far = max(far, l) }
        }
        return far <= near
    }
}

extension Shot {
    var pixels: CGImage? { image?.cgImage(forProposedRect: nil, context: nil, hints: nil) }
}

extension Shot {
    /// The place, on the text the model named. In a picture that was not made much smaller the model's own aim is good, and
    /// better than the text beside a checkbox or a field: there the text counts only when it stands in the picture once and
    /// the aim is well beside it. nil: it is a text that is not found, and then the guess is worth nothing.
    func exact(_ p: Point) async -> (Point, Words.Hit?)? {
        if !p.asked.isEmpty, let h = Words.find(p.asked, row: p.row, by: CGPoint(x: p.x, y: p.y), in: await lines?.value ?? []), h.want == Words.split(p.asked) {
            return (Point(x: h.box.midX, y: h.box.midY, label: p.label, asked: p.asked, row: p.row), h)
        }
        guard shrunk else {
            let all = await lines?.value ?? [], size = place?.frame.size ?? image?.size ?? .zero
            guard let h = Words.only(p.label, in: all) else { return (p, nil) }
            let dx = max(h.box.minX - p.x, 0, p.x - h.box.maxX) * size.width, dy = max(h.box.minY - p.y, 0, p.y - h.box.maxY) * size.height
            return hypot(dx, dy) > 60 ? (Point(x: h.box.midX, y: h.box.midY, label: p.label, row: p.row), h) : (p, nil)
        }
        guard let h = Words.find(p.label, row: p.row, by: CGPoint(x: p.x, y: p.y), in: await lines?.value ?? []) else { return p.row.isEmpty ? (p, nil) : nil }
        return (Point(x: h.box.midX, y: h.box.midY, label: p.label, row: p.row), h)
    }
}

extension Watcher {
    /// Where on the screen an answer points now: at the place it had, or, when its text has moved on (a log that runs),
    /// at the same line where it stands by now.
    func find(_ guess: Point, in shot: Shot) async -> CGPoint? {
        let begun = epoch
        guard let (p, hit) = await shot.exact(guess), epoch == begun else { return nil }
        // a text is read again, not compared as a picture: two lines of a log look alike to that
        guard let hit else { return await spot(p, in: shot) }
        guard !locked, let place = shot.place else { return nil }
        var f = place.frame
        if let id = place.window { guard let w = Watcher.windows().first(where: { $0.id == id }) else { return nil }; f = w.frame }
        /// What stands in this part of the screen now, and where the text is in it.
        func look(_ part: CGRect, _ hit: Words.Hit, well: Bool) async -> CGPoint? {
            var id: CGDirectDisplayID = 0, n: UInt32 = 0
            guard CGGetDisplaysWithPoint(CGPoint(x: part.midX, y: part.midY), 1, &id, &n) == .success, n > 0 else { return nil }
            let screen = CGDisplayBounds(id), r = part.intersection(screen)
            guard r.width > 8, r.height > 8, let now = try? await Watcher.picture(of: { $0.displays.first { $0.displayID == id } }, area: r.offsetBy(dx: -screen.minX, dy: -screen.minY), fit: { $0 }).image, epoch == begun,
                  let b = Words.again(hit, in: await Words.read(now, well: well)), epoch == begun, !locked else { return nil }
            return CGPoint(x: r.minX + b.midX * r.width, y: r.minY + b.midY * r.height)
        }
        // first where it stood: its line, and a little above and below
        let was = CGRect(x: f.minX + hit.box.minX * f.width, y: f.minY + hit.box.minY * f.height, width: hit.box.width * f.width, height: hit.box.height * f.height)
        let strip = was.insetBy(dx: -300, dy: -14).intersection(f)
        var here = hit; here.box = CGRect(x: (was.minX - strip.minX) / strip.width, y: (was.minY - strip.minY) / strip.height, width: was.width / strip.width, height: was.height / strip.height)
        if hit.known, let at = await look(strip, here, well: false), abs(at.y - was.midY) < 10, abs(at.x - was.midX) < 20 { return CGPoint(x: was.midX, y: at.y) }      // (in a narrow strip a word's place across is only a rough one)
        guard epoch == begun else { return nil }
        return await look(f, hit, well: true)
    }
    /// The place on the screen now, or nil when something else is there: scrolled, covered, closed, resized. The screen
    /// is looked at once more for it, only around the place; that picture is compared and thrown away.
    func spot(_ p: Point, in shot: Shot) async -> CGPoint? {
        guard let place = shot.place, !locked else { return nil }
        let begun = epoch
        var f = place.frame
        if let id = place.window {
            guard let w = Watcher.windows().first(where: { $0.id == id }), abs(w.frame.width - f.width) < 1, abs(w.frame.height - f.height) < 1 else { return nil }
            f = w.frame
        }
        let at = CGPoint(x: f.minX + p.x * f.width, y: f.minY + p.y * f.height)
        var id: CGDirectDisplayID = 0, n: UInt32 = 0
        guard CGGetDisplaysWithPoint(at, 1, &id, &n) == .success, n > 0 else { return nil }
        let seen = f.intersection(CGDisplayBounds(id))                       // a window may hang over the edge
        // (a window's picture is empty at its rounded corners, where the screen shows what lies behind: keep off them)
        let edge = place.window != nil && seen.width > 80 && seen.height > 80 ? Patch.corner : 0
        let r = Patch.around(at, in: seen.insetBy(dx: edge, dy: edge))
        let more = r.insetBy(dx: 0, dy: -Patch.reach).intersection(CGDisplayBounds(id))
        guard r.width > 8, r.height > 8, let now = try? await area(more, on: id).pixels, epoch == begun, let then = shot.pixels else { return nil }
        let part = CGRect(x: (r.minX - f.minX) / f.width, y: (r.minY - f.minY) / f.height, width: r.width / f.width, height: r.height / f.height)
        return await Task.detached { Patch.same(then, part, now: now, strip: r, shown: more) }.value ? at : nil
    }
}

/// The ring on the screen. It takes no clicks, is in no screenshot, and goes at the first click or scroll, or by itself.
@MainActor
final class Pointer {
    static let stays: TimeInterval = 20, waits: TimeInterval = 60      // (while the next of several places is still to come)
    private var layer: NSPanel?
    private var gone: Task<Void, Never>?
    private var watch: Any?
    var visible: Bool { layer != nil }

    func show(_ at: CGPoint, label: String, shared: Bool, more: Bool = false) {
        hide()
        let main = NSScreen.screens.first?.frame.height ?? 0, p = NSPoint(x: at.x, y: main - at.y)
        guard let s = NSScreen.screens.first(where: { NSMouseInRect(p, $0.frame, false) }) else { return }
        let l = NSPanel(contentRect: s.frame, styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: false)
        l.setFrame(s.frame, display: false)
        l.level = .statusBar; l.isOpaque = false; l.backgroundColor = .clear; l.hasShadow = false; l.ignoresMouseEvents = true; l.hidesOnDeactivate = false
        l.isReleasedWhenClosed = false; l.collectionBehavior = [.fullScreenAuxiliary, .transient]; l.sharingType = shared ? .readOnly : .none
        l.title = "Ghost AI ring"
        l.contentView = NSHostingView(rootView: RingView(at: CGPoint(x: p.x - s.frame.minX, y: s.frame.maxY - p.y), label: label, size: s.frame.size))
        layer = l
        l.orderFrontRegardless()
        AccessibilityNotification.Announcement(label.isEmpty ? "Shown on the screen" : "Shown on the screen: \(label)").post()
        // (what is clicked elsewhere, not what: macOS tells this without a permission; clicks in our own box do not count)
        watch = NSEvent.addGlobalMonitorForEvents(matching: [.leftMouseDown, .rightMouseDown, .scrollWheel]) { [weak self] _ in MainActor.assumeIsolated { self?.hide() } }
        gone = Task { [weak self] in try? await Task.sleep(for: .seconds(more ? Pointer.waits : Pointer.stays)); if !Task.isCancelled { self?.hide() } }
    }
    func hide() {
        gone?.cancel(); gone = nil
        if let w = watch { NSEvent.removeMonitor(w); watch = nil }
        layer?.orderOut(nil); layer?.contentView = nil; layer = nil
    }

    /// Where the question box has to go so that it does not lie over the ring: the nearest free place. The same
    /// origin when it is not in the way; nil when there is no room.
    nonisolated static func aside(_ box: NSRect, from p: NSPoint, in v: NSRect) -> NSPoint? {
        let keep = NSRect(x: p.x - 90, y: p.y - 80, width: 180, height: 130)          // the ring and its label
        if !box.intersects(keep) { return box.origin }
        let y = min(max(box.minY, v.minY), max(v.minY, v.maxY - box.height)), x = min(max(box.minX, v.minX), max(v.minX, v.maxX - box.width))
        let free = [NSPoint(x: keep.minX - box.width, y: y), NSPoint(x: keep.maxX, y: y), NSPoint(x: x, y: keep.minY - box.height), NSPoint(x: x, y: keep.maxY)]
            .filter { v.insetBy(dx: -1, dy: -1).contains(NSRect(origin: $0, size: box.size)) }
        return free.min { hypot($0.x - box.minX, $0.y - box.minY) < hypot($1.x - box.minX, $1.y - box.minY) }
    }
}

struct Ring: View {
    var body: some View {
        ZStack {
            if NSWorkspace.shared.accessibilityDisplayShouldReduceMotion { circle(0) }
            else { TimelineView(.animation) { t in circle(t.date.timeIntervalSinceReferenceDate.truncatingRemainder(dividingBy: 1.4) / 1.4) } }
        }.frame(width: 110, height: 110)
    }
    private func circle(_ k: Double) -> some View {
        ZStack {
            Circle().stroke(Look.accent.opacity(0.8 * (1 - k)), lineWidth: 3).frame(width: 52 + 50 * k, height: 52 + 50 * k)
            Circle().stroke(.white, lineWidth: 7).frame(width: 52, height: 52).shadow(color: .black.opacity(0.5), radius: 4)
            Circle().stroke(Look.accent, lineWidth: 4).frame(width: 52, height: 52)
        }
    }
}
struct RingView: View {
    let at: CGPoint, label: String, size: CGSize
    var body: some View {
        ZStack(alignment: .topLeading) {
            Color.clear
            Ring().position(at)
            if !label.isEmpty {
                HStack(spacing: 6) {
                    Ghost().fill(.white).frame(width: 14, height: 14)
                    Text(verbatim: label.count > 40 ? label.prefix(40) + "…" : label).font(.system(size: 13, weight: .semibold)).foregroundStyle(.white).lineLimit(1)
                }
                .padding(.horizontal, 12).frame(height: 28).background(Capsule().fill(Look.accent).shadow(color: .black.opacity(0.4), radius: 5))
                .fixedSize()
                .position(x: min(max(at.x, 150), max(150, size.width - 150)), y: at.y + 50 > size.height - 20 ? at.y - 50 : at.y + 50)
            }
        }.frame(width: size.width, height: size.height).accessibilityHidden(true)
    }
}
