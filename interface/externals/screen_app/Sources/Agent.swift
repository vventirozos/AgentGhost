import Foundation

/// One exchange. The whole conversation lives here, in memory: the agent is sent all of it each time and stores none.
struct Exchange: Identifiable {
    let id = UUID()
    let question: String
    var shots: [(shot: Shot, caption: String)]
    var answer = ""
    var status = ""
    var error = ""
    var done = false
}

enum StreamEvent: Equatable {
    case text(String), retract, step(String), failed(String), finished
}

enum Wire {
    /// Past this many pictures the oldest questions are sent without theirs.
    static let maxPictures = 12
    /// And past this many bytes of them: the agent takes at most 10 MB of JSON, and base64 adds a third.
    static let maxPictureBytes = 6_500_000

    /// The questions whose pictures are sent.
    static func withPictures(_ chat: [Exchange]) -> Set<UUID> {
        var room = maxPictures, bytes = maxPictureBytes
        var withPictures = Set<UUID>()
        for e in chat.reversed() where !e.shots.isEmpty && !(e.done && e.answer.isEmpty) {
            let b = e.shots.reduce(0) { $0 + $1.shot.jpeg.count }
            if !withPictures.isEmpty && (e.shots.count > room || b > bytes) { break }     // the newest always go
            room -= e.shots.count; bytes -= b
            withPictures.insert(e.id)
        }
        return withPictures
    }

    static func messages(_ chat: [Exchange]) -> [[String: Any]] {
        let withPictures = withPictures(chat)
        var out: [[String: Any]] = []
        for e in chat {
            if e.done && e.answer.isEmpty { continue }           // it failed: nothing was said
            if withPictures.contains(e.id) {
                var parts: [[String: Any]] = e.shots.map {
                    ["type": "image_url", "image_url": ["url": $0.shot.dataURL], "caption": $0.caption]
                }
                parts.append(["type": "text", "text": e.question])
                out.append(["role": "user", "content": parts])
            } else { out.append(["role": "user", "content": e.question]) }
            if e.done { out.append(["role": "assistant", "content": e.answer]) }
        }
        return out
    }

    static func request(url: URL, key: String, session: String, chat: [Exchange]) throws -> URLRequest {
        var r = URLRequest(url: url, timeoutInterval: 120)    // silence; the agent sends a keep-alive every 30 s
        r.httpMethod = "POST"
        r.setValue("application/json", forHTTPHeaderField: "Content-Type")
        r.setValue(key, forHTTPHeaderField: "X-Ghost-Key")
        r.setValue("1", forHTTPHeaderField: "X-Ghost-Screen")
        r.setValue("steps", forHTTPHeaderField: "X-Ghost-Progress")
        r.setValue("900", forHTTPHeaderField: "X-Ghost-Client-Timeout")
        if let o = ProcessInfo.processInfo.environment["GHOST_SCREEN_ORIGIN"] { r.setValue(o, forHTTPHeaderField: "X-Ghost-Origin") }
        r.httpBody = try JSONSerialization.data(withJSONObject: ["stream": true, "session_id": "screen:" + session, "messages": messages(chat)])
        return r
    }

    /// One line of the reply stream.
    static func parse(_ line: String) -> StreamEvent? {
        guard line.hasPrefix("data:") else { return nil }            // comments, `event:` names, keep-alives
        let data = line.dropFirst(5).trimmingCharacters(in: .whitespacesAndNewlines)
        if data == "[DONE]" { return .finished }
        guard let o = try? JSONSerialization.jsonObject(with: Data(data.utf8)) as? [String: Any] else { return nil }
        if let e = o["error"], !(e is NSNull) { return .failed((e as? [String: Any])?["message"] as? String ?? "\(e)") }
        if let g = o["ghost"] as? [String: Any] {
            if g["retract"] as? Bool == true { return .retract }     // what was shown is dropped, the whole reply follows
            if let p = g["progress"] as? [String: Any] { return (p["label"] as? String).map { .step($0) } }
        }
        let delta = ((o["choices"] as? [[String: Any]])?.first?["delta"] as? [String: Any])?["content"] as? String
        return (delta?.isEmpty ?? true) ? nil : .text(delta!)
    }

    /// No cache on disk, and no redirect is followed: one would send the pictures somewhere else.
    final class NoRedirect: NSObject, URLSessionTaskDelegate {
        func urlSession(_ s: URLSession, task: URLSessionTask, willPerformHTTPRedirection r: HTTPURLResponse,
                        newRequest: URLRequest) async -> URLRequest? { nil }
    }
    /// The Mac's proxy settings are not used either: a proxy would get the pictures and the key.
    static let plain: URLSessionConfiguration = {
        let c = URLSessionConfiguration.ephemeral
        c.connectionProxyDictionary = [:]; c.urlCache = nil
        return c
    }()
    private static let net = URLSession(configuration: plain, delegate: NoRedirect(), delegateQueue: nil)

    static func ask(_ r: URLRequest, on event: @escaping @MainActor (StreamEvent) -> Void) async {
        do {
            let (bytes, resp) = try await net.bytes(for: r)
            let code = (resp as? HTTPURLResponse)?.statusCode ?? 0
            guard code == 200 else {
                var body = ""
                for try await l in bytes.lines { body += l; if body.count > 4000 { break } }
                let o = (try? JSONSerialization.jsonObject(with: Data(body.utf8))) as? [String: Any]
                let m = (o?["error"] as? [String: Any])?["message"] as? String ?? o?["error"] as? String ?? o?["detail"] as? String
                await event(.failed(code == 401 || code == 403 ? "The agent refused the key. Check it in Settings."
                    : code == 413 ? "The pictures of this conversation are more than the agent takes. Start a new one (⌘N)."
                    : m ?? "The agent answered with error \(code)."))
                return
            }
            var buf: [UInt8] = []                                // (`bytes.lines` also splits at U+2028, inside a reply)
            for try await b in bytes {
                if b != 10 { buf.append(b); continue }
                defer { buf.removeAll(keepingCapacity: true) }
                guard let e = parse(String(decoding: buf, as: UTF8.self)) else { continue }
                await event(e)
                if e == .finished { return }
                if case .failed = e { return }
            }
            let end = parse(String(decoding: buf, as: UTF8.self))
            if let end { await event(end) }
            if case .failed = end { return }
            if end != .finished { await event(.failed("The reply was cut off.")) }      // the agent always says when it is done
        } catch is CancellationError {
            await event(.finished)
        } catch let e as URLError where e.code == .cancelled {
            await event(.finished)
        } catch {
            await event(.failed("Can't reach the agent: \(error.localizedDescription)"))
        }
    }
}
