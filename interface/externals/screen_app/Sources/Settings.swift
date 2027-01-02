import AppKit
import Carbon.HIToolbox
import ServiceManagement
import Security

/// What the user chose. The agent's key lives in the Keychain, everything else in the app's defaults.
enum Settings {
    /// (the self-test has its own: it must never touch what the user chose)
    /// Self-tests that run side by side need a name each (GHOST_AI_RUN), or they overwrite each other's settings.
    static let testSuite = "local.ghost.screen.self-test" + (ProcessInfo.processInfo.environment["GHOST_AI_RUN"].map { "." + $0 } ?? "")
    static let testing = CommandLine.arguments.contains("--self-test")
    static let defaults = testing ? UserDefaults(suiteName: testSuite)! : UserDefaults.standard

    static var address: String {
        get { defaults.string(forKey: "address") ?? "" }
        set { defaults.set(newValue.trimmingCharacters(in: .whitespacesAndNewlines), forKey: "address") }
    }
    static var wholeScreen: Bool {
        get { defaults.bool(forKey: "wholeScreen") }
        set { defaults.set(newValue, forKey: "wholeScreen") }
    }
    /// The keys that open the box: a few that few apps use, for when one of them takes the first.
    static let hotKeys: [(name: String, code: Int, mods: Int)] = [
        ("⌃⌥S", kVK_ANSI_S, controlKey | optionKey), ("⌃⌥Space", kVK_Space, controlKey | optionKey),
        ("⌃⌥G", kVK_ANSI_G, controlKey | optionKey), ("⌃⇧Space", kVK_Space, controlKey | shiftKey),
    ]
    static var hotKey: Int {
        get { min(max(defaults.integer(forKey: "hotKey"), 0), hotKeys.count - 1) }
        set { defaults.set(newValue, forKey: "hotKey") }
    }
    // MARK: voice and the dashboard

    /// Where the web interface is: the dashboard, and the speech services behind it.
    static var dashboard: String {
        get { defaults.string(forKey: "dashboard") ?? "" }
        set { defaults.set(newValue.trimmingCharacters(in: .whitespacesAndNewlines), forKey: "dashboard") }
    }
    /// `https://host:8080` from whatever was typed, or nil. Without one, the agent's host with the interface's port.
    static func interface(_ typed: String, agent: String) -> URL? {
        var s = typed.trimmingCharacters(in: .whitespacesAndNewlines)
        if s.isEmpty {
            guard let a = endpoint(agent), var c = URLComponents(url: a, resolvingAgainstBaseURL: false) else { return nil }
            c.scheme = "https"; c.port = 8080; c.path = ""
            return c.url
        }
        if !s.contains("://") { s = "https://" + s }
        guard var c = URLComponents(string: s), let h = c.host, !h.isEmpty, ["http", "https"].contains(c.scheme ?? "") else { return nil }
        if c.port == nil && c.scheme == "https" && typed.range(of: #":\d+"#, options: .regularExpression) == nil { c.port = 8080 }
        c.path = ""; c.query = nil; c.fragment = nil
        return c.url
    }
    static var interfaceURL: URL? { interface(dashboard, agent: address) }
    static var wake: Bool {
        get { defaults.bool(forKey: "wake") }
        set { defaults.set(newValue, forKey: "wake") }
    }
    /// The cloud on top of the voice window.
    static var cloud: Bool {
        get { defaults.object(forKey: "cloud") as? Bool ?? true }
        set { defaults.set(newValue, forKey: "cloud") }
    }
    /// Where the voice window was dragged to: the middle of its top edge. nil: the top of the screen the pointer is on.
    static var barPlace: NSPoint? {
        get { (defaults.array(forKey: "barPlace") as? [Double]).flatMap { $0.count == 2 ? NSPoint(x: $0[0], y: $0[1]) : nil } }
        set { defaults.set(newValue.map { [Double($0.x), Double($0.y)] }, forKey: "barPlace") }
    }
    /// The same for the minimized one. nil: the lower right corner.
    static var miniPlace: NSPoint? {
        get { (defaults.array(forKey: "miniPlace") as? [Double]).flatMap { $0.count == 2 ? NSPoint(x: $0[0], y: $0[1]) : nil } }
        set { defaults.set(newValue.map { [Double($0.x), Double($0.y)] }, forKey: "miniPlace") }
    }
    static var speak: Bool {
        get { defaults.object(forKey: "speak") as? Bool ?? true }
        set { defaults.set(newValue, forKey: "speak") }
    }
    /// How Ghost is heard: "headphones", "speakers" (the microphone hears them, so it is not listened to while Ghost
    /// reads) or "auto" (by the output device).
    static let outputs = [(name: "Automatic", id: "auto"), (name: "Headphones", id: "headphones"), (name: "Speakers", id: "speakers")]
    static var output: String {
        get { let v = defaults.string(forKey: "output") ?? "auto"; return outputs.contains { $0.id == v } ? v : "auto" }
        set { defaults.set(newValue, forKey: "output") }
    }
    /// "" is whatever the Mac uses.
    static var micUID: String {
        get { defaults.string(forKey: "micUID") ?? "" }
        set { defaults.set(newValue, forKey: "micUID") }
    }
    static var speakerUID: String {
        get { defaults.string(forKey: "speakerUID") ?? "" }
        set { defaults.set(newValue, forKey: "speakerUID") }
    }
    /// The keys that start talking. The first is also a choice for the question box: whoever asks first gets it.
    static let talkKeys: [(name: String, code: Int, mods: Int)] = [
        ("⌃⌥Space", kVK_Space, controlKey | optionKey), ("⌃⌥T", kVK_ANSI_T, controlKey | optionKey), ("⌃⇧T", kVK_ANSI_T, controlKey | shiftKey),
    ]
    static var talkKey: Int {
        get { min(max(defaults.integer(forKey: "talkKey"), 0), talkKeys.count - 1) }
        set { defaults.set(newValue, forKey: "talkKey") }
    }

    /// The keys that open the reply window, ready to be typed in. The first is also a choice for the question box, which gets it first.
    static let replyKeys: [(name: String, code: Int, mods: Int)] = [
        ("⌃⌥G", kVK_ANSI_G, controlKey | optionKey), ("⌃⌥R", kVK_ANSI_R, controlKey | optionKey), ("⌃⇧G", kVK_ANSI_G, controlKey | shiftKey),
    ]
    static var replyKey: Int {
        get { min(max(defaults.integer(forKey: "replyKey"), 0), replyKeys.count - 1) }
        set { defaults.set(newValue, forKey: "replyKey") }
    }

    /// Never captured, whatever is asked. The user adds to it from the menu.
    static let builtInHidden: Set<String> = [
        "com.apple.keychainaccess", "com.apple.Passwords", "com.1password.1password", "com.agilebits.onepassword7",
        "com.bitwarden.desktop", "com.lastpass.LastPass", "com.dashlane.dashlanephonefinal", "org.keepassxc.keepassxc",
        "com.apple.SecurityAgent", "com.apple.Passwords.MenuBarExtra", "com.apple.LocalAuthentication.UIAgent",
    ]
    static var userHidden: [String] {
        get { defaults.stringArray(forKey: "hiddenApps") ?? [] }
        set { defaults.set(newValue, forKey: "hiddenApps") }
    }
    /// Only what was asked for: an app hidden from the menu while the settings were open stays hidden.
    static func show(_ again: Set<String>) { userHidden = userHidden.filter { !again.contains($0) } }
    /// A window whose title holds one of these is never captured (banking in a browser, private windows).
    static var hiddenWords: [String] {
        get { defaults.stringArray(forKey: "hiddenWords") ?? ["bank", "incognito", "private browsing", "password", "1password", "bitwarden"] }
        set { defaults.set(newValue.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }, forKey: "hiddenWords") }
    }
    /// What was typed in the settings: one word per line or with commas, the field takes both.
    static func words(_ typed: String) -> [String] { typed.components(separatedBy: CharacterSet(charactersIn: ",;").union(.newlines)) }

    static func hiddenWord(_ title: String?) -> String? {
        let t = (title ?? "").lowercased()
        return hiddenWords.first { !$0.isEmpty && t.contains($0.lowercased()) }
    }
    static func isHidden(bundle: String?, title: String?) -> Bool {
        if let b = bundle, builtInHidden.contains(b) || userHidden.contains(b) { return true }
        let t = (title ?? "").lowercased()
        return hiddenWords.contains { !$0.isEmpty && t.contains($0.lowercased()) }
    }

    /// Opening at login: macOS keeps it, and may want it allowed in System Settings → General → Login Items.
    static var atLogin: Bool { SMAppService.mainApp.status == .enabled || SMAppService.mainApp.status == .requiresApproval }
    static func setAtLogin(_ on: Bool) -> String? {
        do { if on { try SMAppService.mainApp.register() } else { try SMAppService.mainApp.unregister() } }
        catch { return error.localizedDescription }
        return SMAppService.mainApp.status == .requiresApproval ? "Allow it in System Settings → General → Login Items." : nil
    }

    // MARK: key

    private static let item: [String: Any] = [
        kSecClass as String: kSecClassGenericPassword,
        kSecAttrService as String: "Ghost Screen", kSecAttrAccount as String: "agent key",
    ]
    /// For the checks that talk to a real agent: its key for this run only, never written to the Keychain.
    nonisolated(unsafe) static var keyForCheck: String?
    static var key: String {
        get {
            if let k = keyForCheck { return k }
            var q = item
            q[kSecReturnData as String] = true
            var out: AnyObject?
            guard SecItemCopyMatching(q as CFDictionary, &out) == errSecSuccess, let d = out as? Data else { return "" }
            return String(data: d, encoding: .utf8) ?? ""
        }
    }

    /// Replaces the key; the old one stays when the Keychain refuses.
    static func setKey(_ new: String) -> Bool {
        let v = new.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !v.isEmpty else { return false }
        if v == key { return true }
        let data = [kSecValueData as String: Data(v.utf8)]
        let s = SecItemUpdate(item as CFDictionary, data as CFDictionary)
        return s == errSecSuccess || (s == errSecItemNotFound
            && SecItemAdd(item.merging(data) { $1 } as CFDictionary, nil) == errSecSuccess)
    }

    /// `http://host:8000` from whatever was typed, or nil.
    static func endpoint(_ text: String) -> URL? {
        var s = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !s.isEmpty else { return nil }
        if !s.contains("://") { s = "http://" + s }
        guard var c = URLComponents(string: s), let h = c.host, !h.isEmpty, ["http", "https"].contains(c.scheme ?? "") else { return nil }
        if c.port == nil && c.scheme == "http" { c.port = 8000 }
        c.path = "/api/chat"
        c.query = nil
        return c.url
    }
}
