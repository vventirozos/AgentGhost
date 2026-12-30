import AppKit
import Vision

/// The text in a picture and where it stands, read on this Mac. The model says which text it means; where that is, it can
/// only guess on a large screen, because it gets the picture made smaller. Here it is read in full size.
/// Measured on an invented 6144 × 3456 screen of 11 to 13-point type: 35 of 35 words, at most 2 points off, 1.7 s.
enum Words {
    struct Word: Equatable, Sendable { let text: String; let box: CGRect }        // of the picture, 0 to 1, from the top left
    struct Line: Equatable, Sendable {
        let words: [Word]
        /// What stands beside it at the same height, the nearest first: a table is read cell by cell.
        var left: [String] = [], right: [String] = []
        var box: CGRect { words.map(\.box).reduce(.null) { $0.union($1) } }
    }
    struct Hit: Equatable, Sendable {
        var known: Bool { want.count + before.count + after.count >= 4 }      // its own line tells it from others, also in a small part of the screen
        var box: CGRect; let  before: [String], after: [String], left: [String], right: [String], want: [String]
    }      // before: the words to its left, the nearest first

    nonisolated(unsafe) private(set) static var trouble = ""         // why the last reading that failed did

    static func split(_ t: String) -> [String] { t.lowercased().split { !$0.isLetter && !$0.isNumber }.map(String.init) }

    /// In pieces: a very large picture read as one gives nothing. They overlap, so that no word is cut in every piece.
    /// `well`: a second time in pieces that lie half a piece further, so that a line cut in one is whole in the other.
    static func read(_ image: CGImage, well: Bool = false) async -> [Line] {
        await ready.value
        let lines = await tried(image, 0)
        return well && image.width > 1600 ? lines + (await tried(image, 0.5)) : lines
    }
    private static func tried(_ image: CGImage, _ shift: CGFloat) async -> [Line] {
        for wait in [1, 0] {
            let (lines, failed) = await once(image, shift)
            if !failed || wait == 0 { return lines }
            try? await Task.sleep(for: .seconds(wait))
        }
        return []
    }
    private static func once(_ image: CGImage, _ shift: CGFloat = 0) async -> ([Line], failed: Bool) {
        await withCheckedContinuation { k in DispatchQueue.global(qos: .userInitiated).async { k.resume(returning: readNow(image, shift)) } }
    }
    private static func readNow(_ image: CGImage, _ shift: CGFloat) -> ([Line], failed: Bool) {
        let W = CGFloat(image.width), H = CGFloat(image.height), across = max(1, Int((W / 1600).rounded(.up))), nx = across + (shift > 0 ? 1 : 0), ny = max(1, Int((H / 1200).rounded(.up)))
        let tw = W / CGFloat(across), th = H / CGFloat(ny), lock = NSLock()
        var failed = false
        var parts = [[Line]](repeating: [], count: nx * ny)
        DispatchQueue.concurrentPerform(iterations: nx * ny) { i in
            let r = CGRect(x: (CGFloat(i % nx) - shift) * tw, y: CGFloat(i / nx) * th, width: tw, height: th).insetBy(dx: nx > 1 ? -200 : 0, dy: ny > 1 ? -40 : 0)
                .intersection(CGRect(x: 0, y: 0, width: W, height: H)).integral
            guard let piece = image.cropping(to: r) else { return }
            let q = VNRecognizeTextRequest(); q.recognitionLevel = .accurate; q.usesLanguageCorrection = false
            do { try VNImageRequestHandler(cgImage: piece).perform([q]) } catch { lock.lock(); trouble = "\(error)"; failed = true; lock.unlock() }
            var found = (q.results ?? []).compactMap { o -> Line? in
                guard let t = o.topCandidates(1).first else { return nil }
                let s = t.string; var words: [Word] = [], at = s.startIndex
                while at < s.endIndex {
                    guard let a = s[at...].firstIndex(where: { $0.isLetter || $0.isNumber }) else { break }
                    let b = s[a...].firstIndex { !$0.isLetter && !$0.isNumber } ?? s.endIndex
                    if let x = try? t.boundingBox(for: a..<b)?.boundingBox {
                        words.append(Word(text: s[a..<b].lowercased(), box: CGRect(x: (r.minX + x.minX * r.width) / W, y: (r.minY + (1 - x.maxY) * r.height) / H, width: x.width * r.width / W, height: x.height * r.height / H)))
                    }
                    at = b
                }
                return words.isEmpty ? nil : Line(words: words)
            }
            let boxes = found.map(\.box)
            for k in found.indices {
                let row = found.indices.filter { $0 != k && abs(boxes[$0].midY - boxes[k].midY) < boxes[k].height / 2 }
                found[k].left = row.filter { boxes[$0].midX < boxes[k].midX }.sorted { boxes[$0].midX > boxes[$1].midX }.flatMap { found[$0].words.reversed().map(\.text) }
                found[k].right = row.filter { boxes[$0].midX > boxes[k].midX }.sorted { boxes[$0].midX < boxes[$1].midX }.flatMap { found[$0].words.map(\.text) }
            }
            lock.lock(); parts[i] = found; lock.unlock()
        }
        return (parts.flatMap { $0 }, failed)
    }

    private static func places(_ want: [String], in l: Line) -> [Hit] {
        guard !want.isEmpty, l.words.count >= want.count else { return [] }
        return (0...(l.words.count - want.count)).filter { i in want.indices.allSatisfy { l.words[i + $0].text == want[$0] } }.map { i in
            Hit(box: l.words[i..<(i + want.count)].map(\.box).reduce(.null) { $0.union($1) }, before: l.words[..<i].reversed().map(\.text), after: l.words[(i + want.count)...].map(\.text), left: l.left, right: l.right, want: want)
        }
    }
    /// The text the model named. Its guess (300 to 700 points off on a large screen) only decides between equals.
    static func find(_ label: String, row: String = "", by p: CGPoint, in lines: [Line]) -> Hit? {
        let want = split(label), beside = Set(split(row)).subtracting(want)
        var best: (same: Int, off: Double, hit: Hit)?
        for h in lines.flatMap({ places(want, in: $0) }) {
            // the line it copied says which one, more than its guess does
            let same = beside.intersection(h.before + h.after + h.left + h.right).count
            let off = hypot(h.box.midX - p.x, h.box.midY - p.y)
            if best == nil || same > best!.same || (same == best!.same && off < best!.off) { best = (same, off, h) }
        }
        if let best { return best.hit }
        // a whole line, copied or read with a slip: the line that shares most of its words
        let all = Set(want).union(split(row)); var most = 0, line: Line?
        guard all.count >= 3 else { return nil }
        for l in lines { let n = all.intersection(l.words.map(\.text)).count; if n > most { most = n; line = l } }
        guard let line, most >= 3, most * 10 >= all.count * 6 else { return nil }
        return Hit(box: line.box, before: [], after: [], left: line.left, right: line.right, want: line.words.map(\.text))
    }
    /// The place of a text that is there only once.
    static func only(_ label: String, in lines: [Line]) -> Hit? {
        let want = split(label), all = want.isEmpty ? [] : lines.flatMap { places(want, in: $0) }
        guard let one = all.first, all.allSatisfy({ hypot($0.box.midX - one.box.midX, $0.box.midY - one.box.midY) < 0.005 }) else { return nil }
        return one
    }
    /// The same text in a newer picture, wherever it is by now, known by the words beside it. (Not by its whole line: that
    /// is cut in other places at every reading.)
    static func again(_ h: Hit, in lines: [Line]) -> CGRect? {
        let there = lines.flatMap { places(h.want, in: $0) }
        func off(_ b: CGRect) -> Double { hypot(b.midX - h.box.midX, b.midY - h.box.midY) }
        // nothing beside it to know it by (a button): the only one of its words, and not far away
        if h.want.count < 3, h.before.isEmpty, h.after.isEmpty, h.left.isEmpty, h.right.isEmpty {
            guard let one = there.first, one.before.isEmpty, one.after.isEmpty, there.allSatisfy({ hypot($0.box.midX - one.box.midX, $0.box.midY - one.box.midY) < 0.005 }), off(one.box) < 0.1 else { return nil }
            return one.box
        }
        return there.compactMap { n in agree(h, n).map { ($0, off(n.box), n.box) } }.max { ($0.0, -$0.1) < ($1.0, -$1.1) }?.2
    }
    /// Read a little differently: "fcrry" for "ferry", not "anna" for "maria".
    static func slip(_ a: String, _ b: String) -> Bool {
        guard abs(a.count - b.count) <= 1, max(a.count, b.count) >= 4, !(a + b).contains(where: \.isNumber) else { return false }
        let x = Array(a), y = Array(b), front = zip(x, y).prefix { $0 == $1 }.count, back = zip(x.reversed(), y.reversed()).prefix { $0 == $1 }.count
        return front + back >= max(x.count, y.count) - 1
    }
    /// How many words beside it are the same; nil when it is another place. One may be read differently, but no number:
    /// the rows of a table and the lines of a log differ in those, or in one whole word. With fewer than three beside it all must be the same.
    static func agree(_ a: Hit, _ b: Hit) -> Int? {
        // a line knows itself; a cell of a table or a button is known by what stands beside it
        let own = a.before.count + a.after.count >= 3
        func sides(_ h: Hit) -> ([String], [String]) { own ? (h.before, h.after) : (h.before + h.left, h.after + h.right) }
        let (al, ar) = sides(a), (bl, br) = sides(b)
        var same = 0, other = 0
        for (x, y) in [(al, bl), (ar, br)] { for (p, q) in zip(x, y) {
            if p == q { same += 1 } else if slip(p, q) { other += 1 } else { return nil }
        } }
        if same >= 3 { return other <= 1 ? same : nil }
        return other == 0 && al.count == bl.count && ar.count == br.count ? same : nil
    }
    /// The first reading by a new version of the app makes the system prepare its model: 4 s for one piece, 33 s for twelve
    /// at once (measured on the laptop), 0.1 s from then on. So one small piece with text in it, before it is needed.
    /// While that goes on a reading can fail altogether (seen when two copies of the app began at once), so it is tried
    /// until it worked, and nothing else is read before.
    static let ready = Task.detached(priority: .utility) {
        guard let c = CGContext(data: nil, width: 400, height: 100, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return }
        c.setFillColor(CGColor(gray: 1, alpha: 1)); c.fill(CGRect(x: 0, y: 0, width: 400, height: 100)); c.setFillColor(CGColor(gray: 0, alpha: 1))
        c.textPosition = CGPoint(x: 20, y: 40)
        CTLineDraw(CTLineCreateWithAttributedString(NSAttributedString(string: "Ferry at 9:40", attributes: [.font: NSFont.systemFont(ofSize: 28)])), c)
        guard let i = c.makeImage() else { return }
        for _ in 0..<8 { if await !once(i).0.isEmpty { return }; try? await Task.sleep(for: .seconds(2)) }
    }
}
