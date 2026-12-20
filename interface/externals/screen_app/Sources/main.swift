import AppKit
import Carbon.HIToolbox
import SwiftUI

/// Takes the keyboard without bringing the app to the front: the window being asked about stays in front.
final class AskPanel: NSPanel {
    var onClose: () -> Void = {}
    /// Off: macOS leaves the window out of screenshots, recordings and calls. Our own pictures never hold it either way
    /// (the capture filter leaves this app out).
    var inScreenshots = false { didSet { sharingType = inScreenshots ? .readOnly : .none } }
    override var canBecomeKey: Bool { true }
    override func cancelOperation(_ sender: Any?) { close() }
    override func close() { super.close(); onClose() }
    /// Esc closes wherever the cursor is (a text field would keep it), unless it ends a half-typed character.
    override func sendEvent(_ e: NSEvent) {
        if e.type == .keyDown, e.keyCode == UInt16(kVK_Escape), (firstResponder as? NSTextInputClient)?.hasMarkedText() != true { closeOnce(e); return }
        super.sendEvent(e)
    }
    override func performKeyEquivalent(with e: NSEvent) -> Bool {
        // `characters`: with Command held a Greek or Cyrillic layout gives the Latin letter there
        if e.modifierFlags.intersection([.command, .shift, .option, .control]) == .command, e.characters?.lowercased() == "w" { closeOnce(e); return true }
        return super.performKeyEquivalent(with: e)
    }
    /// A key held down closes one window, not the one behind it as well.
    private func closeOnce(_ e: NSEvent) { if !e.isARepeat { close() } }

    private var fitting = false
    /// The view in the panel, new or made anew, with the top edge where it was and the whole box on the screen.
    func show(_ view: PanelView) {
        let top = NSPoint(x: frame.minX, y: frame.maxY), had = contentViewController != nil
        let host = NSHostingController(rootView: view)
        host.sizingOptions = .preferredContentSize
        contentViewController = host
        layoutIfNeeded()
        if had { setFrameTopLeftPoint(top) }
    }
    override func setFrame(_ r: NSRect, display: Bool) {
        super.setFrame(r, display: display)
        if r.size != .zero { keepOnScreen() }
    }
    func keepOnScreen() {
        guard !fitting, !styleMask.contains(.titled), let v = screen?.visibleFrame, frame.minY < v.minY, frame.height <= v.height else { return }
        fitting = true; setFrameOrigin(NSPoint(x: frame.minX, y: v.minY)); fitting = false
    }
}

@MainActor
final class App: NSObject, NSApplicationDelegate, NSMenuDelegate {
    let watcher = Watcher()
    lazy var chat = Chat(watcher: watcher)
    private var item: NSStatusItem!
    private var panel: AskPanel!
    private var enlarged: AskPanel?
    private var settings: NSWindow?
    private var hotkey: EventHotKeyRef?
    private var hotkeyWorks = false
    private let picker = AreaPicker()
    private var unread = false                      // an answer came while the box was closed

    func applicationDidFinishLaunching(_ n: Notification) {
        Importer.run()
        item = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
        let menu = NSMenu(); menu.delegate = self; item.menu = menu
        icon()
        panel = AskPanel(contentRect: .zero, styleMask: [.nonactivatingPanel, .borderless], backing: .buffered, defer: false)
        panel.show(PanelView(chat: chat))
        panel.isOpaque = false; panel.backgroundColor = .clear; panel.hasShadow = true
        panel.level = .floating; panel.isMovableByWindowBackground = true; panel.hidesOnDeactivate = false
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        panel.inScreenshots = false
        panel.isReleasedWhenClosed = false
        panel.onClose = { [weak self] in self?.chat.closed() }
        chat.close = { [weak self] in self?.panel.close() }
        chat.settings = { [weak self] in self?.openSettings() }
        chat.permission = { [weak self] in self?.permission() }
        chat.selectArea = { [weak self] in self?.selectArea() }
        chat.answered = { [weak self] in guard let self, !self.panel.isVisible else { return }; self.unread = true; self.icon() }
        panel.title = "Ghost Screen"
        chat.enlarge = { [weak self] s, c in self?.enlarge(s, c) }
        // on the next turn: New and the toggles forget from inside the view that is replaced
        chat.forgotten = { [weak self] in DispatchQueue.main.async { self.map { $0.panel.show(PanelView(chat: $0.chat)); $0.chat.focusTick += 1 } } }
        chat.closeEnlarged = { [weak self] in self?.enlarged?.close() }
        NSApp.mainMenu = editMenu()
        registerHotkey()
        watcher.start()
        if !CGPreflightScreenCaptureAccess() { CGRequestScreenCaptureAccess() }
        if Settings.address.isEmpty || Settings.key.isEmpty { openSettings() }
    }

    /// Never shown (the app has no menu of its own), but ⌘V, ⌘C and ⌘A reach a text field only through one.
    private func editMenu() -> NSMenu {
        let edit = NSMenu(title: "Edit")
        for (t, a, k) in [("Undo", "undo:", "z"), ("Cut", "cut:", "x"), ("Copy", "copy:", "c"), ("Paste", "paste:", "v"), ("Select All", "selectAll:", "a")] {
            edit.addItem(withTitle: t, action: Selector((a)), keyEquivalent: k)
        }
        let bar = NSMenu(), i = NSMenuItem()
        i.submenu = edit; bar.addItem(i)
        let file = NSMenu(title: "File"), j = NSMenuItem()          // ⌘W for the settings window
        file.addItem(withTitle: "Close", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")
        j.submenu = file; bar.addItem(j)
        return bar
    }

    private func icon() {
        item.button?.image = Look.menuBar(paused: Settings.paused, dot: unread)
    }

    func menuNeedsUpdate(_ m: NSMenu) {
        m.removeAllItems()
        func add(_ t: String, _ a: Selector, _ k: String = "", _ mods: NSEvent.ModifierFlags = [.command]) {
            let i = m.addItem(withTitle: t, action: a, keyEquivalent: k); i.target = self; i.keyEquivalentModifierMask = mods
        }
        let key = Settings.hotKeys[Settings.hotKey].name
        add(hotkeyWorks ? "Ask About the Screen   \(key)" : "Ask About the Screen (\(key) is taken: choose another in Settings)", #selector(toggle))
        add("Ask About an Area…", #selector(selectArea))
        add(Settings.paused ? "Resume Remembering" : "Pause Remembering", #selector(pause))
        if let f = Watcher.front(), !Settings.builtInHidden.contains(f.bundle) {
            m.addItem(.separator())
            if f.bundle.isEmpty {                       // nothing to remember it by: a title word still hides it
                m.addItem(withTitle: "\(f.app) can't be hidden by name: use a title word in Settings", action: nil, keyEquivalent: "").isEnabled = false
            } else {
                let again = Settings.userHidden.contains(f.bundle)
                add(again ? "Capture \(f.app) Again" : "Never Capture \(f.app)", again ? #selector(showApp(_:)) : #selector(hideApp(_:)))
                m.items.last?.representedObject = f.bundle      // the app named, even if another comes to the front meanwhile
            }
        }
        m.addItem(.separator())
        add("Show in Screenshots", #selector(screenshots)); m.items.last?.state = panel.inScreenshots ? .on : .off
        m.items.last?.toolTip = "Also in recordings and shared screens. Off again when the app restarts."
        if !CGPreflightScreenCaptureAccess() { add("Allow Screen Recording…", #selector(permission)) }
        add("Settings…", #selector(openSettings), ",")
        add("Quit Ghost Screen", #selector(quit), "q")
    }

    /// The box steps aside while an area is marked, and comes back with it.
    @objc func selectArea() {
        let was = panel.isVisible
        panel.orderOut(nil); enlarged?.close()
        picker.start { [weak self] r in
            guard let self else { return }
            guard let (rect, id) = r else { if was { self.reopen() }; return }
            Task { @MainActor in
                var problem = ""
                do { self.chat.pin(try await self.watcher.area(rect, on: id)) } catch { problem = "No picture of the area: " + error.localizedDescription }
                self.reopen(); self.chat.choiceChanged(); self.chat.notice = problem
                if let s = self.chat.pinned { self.chat.show(s) }
            }
        }
    }
    private func reopen() { if panel.isVisible { panel.makeKey() } else { toggle() } }

    @objc func toggle() {
        if picker.active { picker.finish(nil); return }          // the key during marking cancels it
        if panel.isVisible {                            // back to it after clicking elsewhere; closed only from itself
            if panel.isKeyWindow { panel.close() } else { panel.makeKey(); chat.focusTick += 1 }
            return
        }
        chat.refreshTarget()
        if let s = NSScreen.screens.first(where: { $0.frame.contains(NSEvent.mouseLocation) }) ?? NSScreen.main {
            let f = s.visibleFrame
            chat.tallest = min(760, (f.height * 0.8).rounded())
            panel.show(PanelView(chat: chat))
            panel.setFrameTopLeftPoint(NSPoint(x: f.midX - panel.frame.width / 2, y: f.maxY - f.height * 0.1))
            panel.keepOnScreen()
        }
        panel.makeKeyAndOrderFront(nil)
        unread = false; icon()
        chat.focusTick += 1
        chat.opened()
    }

    private func enlarge(_ s: Shot, _ caption: String) {
        guard let img = s.image, let r = img.representations.first, let screen = panel.screen ?? NSScreen.main else { return }
        enlarged?.close()
        let v = screen.visibleFrame, k = screen.backingScaleFactor
        let size = CGSize(width: CGFloat(r.pixelsWide) / k, height: CGFloat(r.pixelsHigh) / k)
        let fit = min(1, v.width * 0.9 / size.width, v.height * 0.85 / size.height)
        let w = AskPanel(contentRect: NSRect(x: 0, y: 0, width: max(320, size.width * fit), height: max(200, size.height * fit)),
                         styleMask: [.nonactivatingPanel, .titled, .closable, .resizable], backing: .buffered, defer: false)
        w.title = caption; w.isReleasedWhenClosed = false; w.isRestorable = false; w.inScreenshots = panel.inScreenshots
        w.level = .floating; w.hidesOnDeactivate = false; w.collectionBehavior = panel.collectionBehavior
        w.contentView = NSHostingView(rootView: Enlarged(image: img))
        w.onClose = { [weak self, weak w] in
            w?.contentView = nil                         // the picture goes with the window
            if self?.enlarged === w { self?.enlarged = nil }
            if self?.panel.isVisible == true { self?.panel.makeKey() }
        }
        enlarged = w
        w.setFrameOrigin(NSPoint(x: v.midX - w.frame.width / 2, y: v.midY - w.frame.height / 2))
        w.makeKeyAndOrderFront(nil)
    }
    @objc func pause() { Settings.paused.toggle(); if Settings.paused { watcher.forget() }; icon() }
    @objc func hideApp(_ i: NSMenuItem) {
        guard let b = i.representedObject as? String, !Settings.userHidden.contains(b) else { return }
        Settings.userHidden.append(b)
        watcher.forget()                                  // pictures that may already show it
    }
    @objc func showApp(_ i: NSMenuItem) {
        guard let b = i.representedObject as? String else { return }
        Settings.userHidden.removeAll { $0 == b }
    }
    @objc func screenshots() { panel.inScreenshots.toggle(); enlarged?.inScreenshots = panel.inScreenshots }
    @objc func permission() {
        CGRequestScreenCaptureAccess()
        NSWorkspace.shared.open(URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture")!)
    }
    @objc func openSettings() {
        settings?.close()
        let w = NSWindow(contentViewController: NSHostingController(rootView: SettingsView(f: SettingsForm(), saved: { [weak self] in
            guard let self else { return nil }
            self.watcher.forget()
            return self.registerHotkey() ? nil : "That key is taken by another app. The box still opens with \(Settings.hotKeys[Settings.hotKey].name)."
        }) { [weak self] in self?.settings?.close() }))
        w.title = "Ghost Screen Settings"; w.styleMask = [.titled, .closable]; w.isReleasedWhenClosed = false; w.isRestorable = false; w.sharingType = .none
        settings = w
        NSApp.activate(ignoringOtherApps: true); w.center(); w.makeKeyAndOrderFront(nil)
    }
    @objc func quit() { NSApp.terminate(nil) }

    /// ⌃⌥S, through the hot-key service: it needs no permission to watch the keyboard.
    private var handler = false
    private var lastKey = Settings.hotKey
    /// The key chosen in the settings; one taken by another app gives way to the one before it.
    @discardableResult func registerHotkey() -> Bool {
        if !handler {
            handler = true
            var spec = EventTypeSpec(eventClass: OSType(kEventClassKeyboard), eventKind: UInt32(kEventHotKeyPressed))
            InstallEventHandler(GetApplicationEventTarget(), { _, _, me in
                let app = Unmanaged<App>.fromOpaque(me!).takeUnretainedValue()
                MainActor.assumeIsolated { app.toggle() }
                return noErr
            }, 1, &spec, Unmanaged.passUnretained(self).toOpaque(), nil)
        }
        if let h = hotkey { UnregisterEventHotKey(h); hotkey = nil }
        let k = Settings.hotKeys[Settings.hotKey]
        // exclusive: an app that asks for it later gets an error. One that holds it without asking for that cannot
        // be seen from here (measured: both get it, and both react).
        func take(_ k: (name: String, code: Int, mods: Int)) -> Bool {
            RegisterEventHotKey(UInt32(k.code), UInt32(k.mods), EventHotKeyID(signature: 0x47485343, id: 1),
                                GetApplicationEventTarget(), OptionBits(kEventHotKeyExclusive), &hotkey) == noErr
        }
        if take(k) { hotkeyWorks = true; lastKey = Settings.hotKey; return true }
        if lastKey != Settings.hotKey { Settings.hotKey = lastKey; hotkeyWorks = take(Settings.hotKeys[lastKey]); return false }
        hotkeyWorks = false
        return false
    }
}

/// `install.sh` leaves the address and key in a file only the user can read; they move to the settings and the
/// Keychain at the next start, and the file is deleted.
enum Importer {
    static func run() {
        let f = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Application Support/Ghost Screen/setup.json")
        guard let d = try? Data(contentsOf: f), let o = try? JSONSerialization.jsonObject(with: d) as? [String: String] else { return }
        if let a = o["address"] { Settings.address = a }
        if o["key"] == nil || Settings.setKey(o["key"]!) { try? FileManager.default.removeItem(at: f) }
    }
}

if CommandLine.arguments.contains("--self-test") {
    Task { @MainActor in exit(await SelfTest.run()) }
    RunLoop.main.run()
}
if let i = CommandLine.arguments.firstIndex(of: "--icons"), CommandLine.arguments.count > i + 1 {
    exit(MainActor.assumeIsolated { Look.writeIcons(CommandLine.arguments[i + 1]) } ? 0 : 1)
}
if let i = CommandLine.arguments.firstIndex(of: "--marker"), CommandLine.arguments.count > i + 5 {
    let a = Array(CommandLine.arguments[(i + 1)...])
    MainActor.assumeIsolated { CaptureCheck.marker(a[0], NSRect(x: Double(a[1])!, y: Double(a[2])!, width: Double(a[3])!, height: Double(a[4])!)) }
    NSApplication.shared.run()
}
if let i = CommandLine.arguments.firstIndex(of: "--check-capture"), CommandLine.arguments.count > i + 1 {
    let path = CommandLine.arguments[i + 1]
    Task { @MainActor in NSApplication.shared.setActivationPolicy(.accessory); await CaptureCheck.run(path); exit(0) }
    NSApplication.shared.run()
}
MainActor.assumeIsolated {
    let delegate = App()
    NSApplication.shared.delegate = delegate
    NSApplication.shared.setActivationPolicy(.accessory)
    withExtendedLifetime(delegate) { NSApplication.shared.run() }
}
