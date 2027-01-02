import AppKit
import SwiftUI

/// What a reply points to on the agent: a picture is shown in it, a file is saved from it. Only the web interface's own
/// `/api/download/…`: an address elsewhere is never loaded by itself, because loading it tells its owner that it was read.
enum Media {
    /// The path of one of our files, as the request needs it, or nil.
    static func own(_ address: String, base: URL?) -> String? {
        guard var c = URLComponents(string: address) else { return nil }
        if c.host != nil || c.scheme != nil {
            guard let base, let b = URLComponents(url: base, resolvingAgainstBaseURL: false), c.scheme?.lowercased() == b.scheme?.lowercased(), c.host == b.host, c.port == b.port else { return nil }
            c.scheme = nil; c.host = nil; c.port = nil
        }
        c.user = nil; c.password = nil; c.fragment = nil
        guard c.path.hasPrefix("/api/download/"), c.path.count > 14, !c.path.split(separator: "/").contains("..") else { return nil }
        return c.string
    }
    static func name(_ path: String) -> String { (URLComponents(string: path)?.path as NSString?)?.lastPathComponent ?? "file" }

    private static let mark = try! NSRegularExpression(pattern: #"(?<![`\\])!\[([^\]\n]*)\]\(<?((?:[^()\s<>]|\([^()\s]*\))+)>?(?:\s+"[^"\n]*")?\)"#)
    /// Our pictures in a line, and the line without them.
    static func pictures(in line: String, base: URL?) -> (rest: String, found: [(alt: String, path: String)]) {
        guard line.contains("![") else { return (line, []) }
        var rest = line, found: [(alt: String, path: String)] = []
        for m in mark.matches(in: line, range: NSRange(line.startIndex..., in: line)).reversed() {
            guard let all = Range(m.range, in: line), let a = Range(m.range(at: 1), in: line), let p = Range(m.range(at: 2), in: line), let path = own(String(line[p]), base: base) else { continue }
            found.insert((String(line[a]), path), at: 0)
            rest.removeSubrange(all)               // (from the end: the places before it stay right)
        }
        return (found.isEmpty ? line : rest, found)
    }
    /// Something in it has to be seen: a picture, a file, a table or code. Reading aloud leaves those out.
    static func toSee(_ text: String) -> Bool {
        if text.contains("](/api/download/") || text.contains("```") { return true }
        return Reply.blocks(text).contains { switch $0.kind { case .picture, .table: return true; default: return false } }
    }

    static let most = 40 << 20
    static func load(_ path: String, session: String) async throws -> Data {
        guard let base = Settings.interfaceURL, !Settings.key.isEmpty, let u = URL(string: path, relativeTo: base)?.absoluteURL, own(u.absoluteString, base: base) != nil else { throw URLError(.badURL) }
        var r = VoiceWire.request(base, "api/download", key: Settings.key); r.url = u; r.httpMethod = "GET"; r.timeoutInterval = 60
        if !session.isEmpty { r.setValue(session, forHTTPHeaderField: "X-Ghost-Session") }
        let d = try await VoiceWire.checked(r)
        guard d.count <= most else { throw URLError(.dataLengthExceedsMaximum) }
        return d
    }
    /// Into the Downloads folder, under a name that is free. A PDF opens; anything else is only shown in the Finder.
    @MainActor static func save(_ path: String, session: String, folder: URL? = nil, open: Bool = true) async throws -> URL {
        let d = try await load(path, session: session)
        guard let dir = folder ?? FileManager.default.urls(for: .downloadsDirectory, in: .userDomainMask).first else { throw CocoaError(.fileNoSuchFile) }
        let u = Page.Guide.free(name(path), in: dir)
        try d.write(to: u, options: .withoutOverwriting)
        if open { if u.pathExtension.lowercased() == "pdf", d.starts(with: Data("%PDF-".utf8)) { NSWorkspace.shared.open(u) } else { NSWorkspace.shared.activateFileViewerSelecting([u]) } }
        return u
    }
}

/// A picture on its way, or here. Kept while the app runs, so that opening the window again does not load it again.
@MainActor final class Remote: ObservableObject {
    @Published private(set) var image: NSImage?
    private(set) var data: Data?                        // the file as it came, for Save
    @Published private(set) var problem = ""
    let path: String, session: String
    private init(_ path: String, _ session: String) { self.path = path; self.session = session }
    private static var kept: [(key: String, it: Remote)] = []
    static func get(_ path: String, session: String) -> Remote {
        let k = session + "\n" + path
        if let r = kept.first(where: { $0.key == k })?.it { return r }
        let r = Remote(path, session); kept.append((k, r)); if kept.count > 24 { kept.removeFirst() }
        r.load(); return r
    }
    /// A new question may make the same file anew: what is drawn after it is loaded again.
    static func forget() { kept = [] }
    func load() {
        problem = ""
        Task {
            do {
                let d = try await Media.load(path, session: session)
                if let i = NSImage(data: d), i.isValid { data = d; image = i } else { problem = "This is not a picture." }
            } catch { problem = error.localizedDescription }
        }
    }
}

/// What a reply may do beyond its text. Set by the window that shows it.
struct ReplyWorld {
    var session = ""
    var enlarge: (Large) -> Void = { _ in }
    var say: (String) -> Void = { _ in }
    @MainActor func save(_ path: String) {
        let s = session, tell = say
        Task { do { let u = try await Media.save(path, session: s); tell("Saved in Downloads: " + u.lastPathComponent) } catch { tell("The file could not be saved: " + error.localizedDescription) } }
    }
}
private struct ReplyWorldKey: EnvironmentKey { static let defaultValue: ReplyWorld? = nil }
extension EnvironmentValues { var reply: ReplyWorld? { get { self[ReplyWorldKey.self] } set { self[ReplyWorldKey.self] = newValue } } }

/// The dashboard's page inside the voice window.
struct PageView: NSViewRepresentable {
    let page: Page
    var top: CGFloat = 0                                // the radius of its upper corners, where it is the window's upper edge
    func makeNSView(context: Context) -> NSView {
        let v = NSView()
        if top > 0 { v.wantsLayer = true; v.layer?.cornerRadius = top; v.layer?.cornerCurve = .continuous; v.layer?.maskedCorners = [.layerMinXMaxYCorner, .layerMaxXMaxYCorner]; v.layer?.masksToBounds = true }
        return v
    }
    func updateNSView(_ v: NSView, context: Context) {
        guard page.web.superview !== v else { return }
        v.subviews.forEach { $0.removeFromSuperview() }
        page.web.frame = v.bounds; page.web.autoresizingMask = [.width, .height]; v.addSubview(page.web)
    }
}

struct RemotePicture: View {
    let alt: String
    @ObservedObject var it: Remote
    @Environment(\.reply) private var world
    var body: some View {
        if let i = it.image {
            Button { world?.enlarge(Large(image: i, title: alt.isEmpty ? Media.name(it.path) : alt, data: it.data, file: Media.name(it.path))) } label: {
                Image(nsImage: i).resizable().aspectRatio(contentMode: .fit).frame(maxWidth: min(528, i.size.width), maxHeight: 320)
                    .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
            }.buttonStyle(.plain).help("Click to enlarge").accessibilityLabel("Picture: " + alt + ". Enlarge.")
                .contextMenu {
                    Button("Save to Downloads") { world?.save(it.path) }
                    Button("Copy Picture") { NSPasteboard.general.clearContents(); NSPasteboard.general.writeObjects([i]) }
                }
        } else if it.problem.isEmpty {
            HStack(spacing: 8) { ProgressView().controlSize(.small); Text("Loading the picture").font(.system(size: 12)).foregroundStyle(.secondary) }.frame(height: 60)
        } else {
            HStack(spacing: 8) {
                Text("The picture could not be loaded: " + it.problem).font(.system(size: 12)).foregroundStyle(.secondary)
                Button("Try again") { it.load() }.controlSize(.small)
            }
        }
    }
}
