import XCTest

/// Walks through the app as a hand does, on a folder of its own (`KORAT_TEST`), and keeps a picture of every stop.
/// `xcodebuild test -project ios/Korat.xcodeproj -scheme Korat -destination 'platform=iOS Simulator,name=…'`; the pictures are in the result.
///
/// Some need more, given to xcodebuild with `TEST_RUNNER_` before the name, and are skipped without it:
/// - `KORAT_TEST_PICTURE`: a picture's path on the Mac the simulator runs on.
/// - `KORAT_TEST_HOST`: `user@host:port` of an SSH server that lets the app's key in, with a home nobody else uses: an instance is installed there.
/// - `KORAT_TEST_KEYS_ONLY`, `KORAT_TEST_PASSWORD`: servers (written the same) that do not know the app's key, one that takes no password and one that does.
/// - `KORAT_TEST_INSTANCE`, `KORAT_TEST_MODELS`: an instance there, and a folder with an image model: a picture is made.
final class Walk: XCTestCase {
    var app: XCUIApplication!

    override func setUp() {
        continueAfterFailure = false
        app = XCUIApplication()
        app.launchEnvironment["KORAT_TEST"] = name.filter(\.isLetter)
    }

    func shot(_ name: String) {
        let a = XCTAttachment(screenshot: XCUIScreen.main.screenshot())
        a.name = name
        a.lifetime = .keepAlways
        add(a)
    }

    func at(_ x: CGFloat, _ y: CGFloat) -> XCUICoordinate { app.windows.firstMatch.coordinate(withNormalizedOffset: CGVector(dx: x, dy: y)) }

    func button(_ id: String, _ wait: Double = 5) -> XCUIElement {
        let b = app.buttons[id].firstMatch
        XCTAssert(b.waitForExistence(timeout: wait), id)
        return b
    }

    /// The app with a script of its own run first (`Core/Script.swift`).
    func open(_ script: String) {
        app.launchEnvironment["KORAT_SCRIPT"] = "new;machine {\"none\":true};create;canvas;wait 0.4;" + script
        app.launch()
        _ = button("add", 12)
        sleep(2)
    }

    /// An instance with no engine made by hand, nodes from the list, a wire by two taps.
    func testFromNothing() {
        app.launch()
        shot("no instance")
        button("new-instance").tap()
        let none = button("no-engine")
        shot("new instance")
        none.tap()
        _ = button("create")
        shot("its name")
        button("create").tap()
        _ = button("add", 10)
        sleep(1)
        shot("empty canvas")
        button("add").tap()
        let search = app.textFields["search"]
        XCTAssert(search.waitForExistence(timeout: 5))
        sleep(1)
        shot("nodes there are")
        search.tap()
        search.typeText("预览")
        sleep(1)
        shot("found")
        button("kind-preview").tap()
        sleep(1)
        shot("a node and its panel")
    }

    /// A node held and moved, held and let go of, tapped; the ground tapped, tapped twice.
    func testFingers() {
        open("add {\"key\":\"load-image\"};add {\"key\":\"resize\"};panel none;select;whole;wait 0.6")
        shot("two nodes")
        let node = at(0.5, 0.42)
        node.press(forDuration: 0.6, thenDragTo: at(0.5, 0.62))
        sleep(1)
        shot("moved")
        // a double tap on the ground: near, then all of it again
        at(0.12, 0.8).doubleTap()
        sleep(1)
        shot("tapped twice")
        at(0.12, 0.8).doubleTap()
        sleep(1)
        at(0.12, 0.8).doubleTap()
        sleep(1)
        at(0.5, 0.62).press(forDuration: 0.8)
        sleep(1)
        shot("menu")
        at(0.05, 0.85).tap()
        sleep(1)
        at(0.5, 0.62).tap()
        sleep(1)
        shot("panel")
    }
}

extension Walk {
    /// A wire by two taps, one by a pull, one from the panel's list; options set in the panel.
    func testWiresAndOptions() {
        // (a node over the other, both at 100 %: the slots are where the script has put them)
        open("add {\"key\":\"load-image\"};add {\"key\":\"resize\"};panel none;select;view 50 -150 0.9;wait 0.5;slots")
        shot("before")
        let ends = app.staticTexts["slots"].label.split(separator: " ").compactMap { Double($0) }
        print("PERF slots \(ends)")
        XCTAssert(ends.count >= 8, "\(ends)")
        // (an output of the first node, the picture; the input for it of the second)
        let there = { (i: Int) in self.app.windows.firstMatch.coordinate(withNormalizedOffset: .zero).withOffset(CGVector(dx: ends[i * 2], dy: ends[i * 2 + 1])) }
        let (out, to) = (there(0), there(3))
        out.tap()
        XCTAssert(app.buttons["新节点"].waitForExistence(timeout: 3))
        shot("a wire waits")
        to.tap()
        sleep(1)
        XCTAssert(!app.buttons["新节点"].exists)
        shot("wired by two taps")
        // off, and on again by a pull
        to.press(forDuration: 0.5, thenDragTo: at(0.85, 0.75), withVelocity: .slow, thenHoldForDuration: 0.4)
        sleep(1)
        shot("let go over the ground")
        at(0.5, 0.12).tap()
        sleep(1)
        out.press(forDuration: 0.5, thenDragTo: to, withVelocity: .slow, thenHoldForDuration: 0.3)
        sleep(1)
        shot("wired by a pull")
    }

    func testPanel() {
        open("add {\"key\":\"load-image\"};add {\"key\":\"resize\"};panel node;wait 0.5")
        let width = app.textFields["width"]
        XCTAssert(width.waitForExistence(timeout: 4))
        shot("panel")
        app.buttons["mode"].firstMatch.tap()
        sleep(1)
        XCTAssert(app.textFields["width"].exists, "the panel is there under its menu")
        shot("a menu with no keyboard")
        app.buttons["倍数"].firstMatch.tap()
        sleep(1)
        shot("chosen")
        app.buttons["mode"].firstMatch.tap()
        app.buttons["宽高"].firstMatch.tap()
        sleep(1)
        width.tap()
        sleep(1)
        width.typeText("768")
        shot("typing a number")
        app.buttons["mode"].firstMatch.tap()
        sleep(1)
        shot("choices")
        app.buttons["最长边"].firstMatch.tap()
        sleep(1)
        XCTAssertEqual(app.buttons["mode"].firstMatch.value as? String, "最长边")
        app.buttons["更多"].firstMatch.tap()
        sleep(1)
        shot("more")
    }
}

extension Walk {
    /// A machine of one's own: `KORAT_TEST_HOST` (`user@host:port`) lets the app's key in and has a home nobody else uses.
    func testMachine() throws {
        guard let host = ProcessInfo.processInfo.environment["KORAT_TEST_HOST"], !host.isEmpty else { throw XCTSkip("KORAT_TEST_HOST is not set") }
        app.launch()
        button("new-instance").tap()
        let field = app.textFields["ssh-host"]
        XCTAssert(field.waitForExistence(timeout: 5))
        field.tap()
        field.typeText(host + "\n")
        let trust = app.buttons["trust"]
        XCTAssert(trust.waitForExistence(timeout: 15))
        shot("a key not known")
        trust.tap()
        XCTAssert(button("make", 20).exists)
        shot("what is there")
        button("make").tap()
        sleep(3)
        shot("a new instance")
        button("create").tap()
        sleep(2)
        shot("being made")
        XCTAssert(button("add", 240).exists)
        shot("its canvas")
        sleep(12)
        shot("later")
    }
}

extension Walk {
    /// A key that is not taken: a password is asked for only where it is of use, and trying again says what came of it.
    func testRefused() throws {
        let env = ProcessInfo.processInfo.environment, hosts = [("KORAT_TEST_KEYS_ONLY", false), ("KORAT_TEST_PASSWORD", true)].compactMap { n, takes in env[n].flatMap { $0.isEmpty ? nil : ($0, takes) } }
        guard !hosts.isEmpty else { throw XCTSkip("KORAT_TEST_KEYS_ONLY is not set") }
        for (host, takes) in hosts {
            app.launch()
            button("new-instance").tap()
            let field = app.textFields["ssh-host"]
            XCTAssert(field.waitForExistence(timeout: 5))
            field.tap()
            field.typeText(host + "\n")
            button("trust", 15).tap()
            let key = button("public-key", 15)
            shot(takes ? "a password will do" : "keys only")
            XCTAssert(key.label.contains("公钥"))
            XCTAssertEqual(app.secureTextFields.firstMatch.exists, takes)
            button("again").tap()
            XCTAssert(app.staticTexts.containing(NSPredicate(format: "label CONTAINS '还是没接受'")).firstMatch.waitForExistence(timeout: 15))
            shot("tried again")
        }
    }

    /// A run goes on while the app is away, and is caught up with. (`KORAT_TEST_HOST` has an instance of that name with a model.)
    func testAway() throws {
        let env = ProcessInfo.processInfo.environment
        guard let host = env["KORAT_TEST_HOST"], !host.isEmpty, let own = env["KORAT_TEST_INSTANCE"], !own.isEmpty, let port = host.split(separator: ":").last.flatMap({ Int($0) }) else { throw XCTSkip("KORAT_TEST_INSTANCE is not set") }
        let user = host.split(separator: ":")[0], dirs = env["KORAT_TEST_MODELS"] ?? ""
        app.launchEnvironment["KORAT_SCRIPT"] = "new;machine {\"host\":\"\(user)\",\"port\":\(port)};wait 2;look {\"trust\":true};wait 4;there {};wait 2;join {\"name\":\"\(own)\"};details {\"id\":1};wait 3;draft {\"dirs\":[\"\(dirs)\"]};keep {};wait 8;done_with_it {};canvas;wait 5;set {\"id\":4,\"key\":\"prompt\",\"value\":\"a red fox in snow, morning\"};set {\"id\":6,\"key\":\"steps\",\"value\":30}"
        app.launch()
        _ = button("run", 60)
        sleep(6)
        button("run").tap()
        sleep(4)
        shot("runs")
        XCUIDevice.shared.press(.home)
        sleep(2)
        shot("away")
        sleep(6)
        app.activate()
        sleep(2)
        shot("back")
        let strip = app.descendants(matching: .any)["strip"].firstMatch
        XCTAssert(strip.waitForExistence(timeout: 5))
        sleep(9)
        shot("later")
        strip.tap()
        sleep(2)
        shot("what was made")
    }
}

extension Walk {
    /// Three nodes that have run, with a picture (`KORAT_TEST_PICTURE`: its path on the Mac the simulator runs on).
    func openRun(_ more: String = "") throws {
        guard let p = ProcessInfo.processInfo.environment["KORAT_TEST_PICTURE"], !p.isEmpty else { throw XCTSkip("KORAT_TEST_PICTURE is not set") }
        open("add {\"key\":\"load-image\"};put_file {\"id\":1,\"path\":\"\(p)\"};wait 0.5;add {\"key\":\"resize\"};add {\"key\":\"preview\"};connect {\"from\":1,\"out\":0,\"to\":2,\"port\":0};connect {\"from\":2,\"out\":0,\"to\":3,\"port\":0};panel none;select;run {\"count\":1};wait 1;whole;wait 0.4;" + more)
        sleep(2)
    }

    func testMask() throws {
        try openRun("select 1;panel node")
        app.buttons["画遮罩…"].firstMatch.tap()
        _ = button("mask-done")
        sleep(1)
        at(0.3, 0.45).press(forDuration: 0.05, thenDragTo: at(0.7, 0.5))
        at(0.35, 0.55).press(forDuration: 0.05, thenDragTo: at(0.6, 0.55))
        sleep(1)
        shot("painted")
        app.buttons["撤销"].firstMatch.tap()
        sleep(1)
        shot("one stroke back")
        button("mask-done").tap()
        sleep(2)
        shot("on the node")
        XCTAssert(app.buttons["编辑遮罩…"].firstMatch.exists)
    }

    func testMany() throws {
        try openRun("many on;wait 0.3")
        at(0.03, 0.15).press(forDuration: 0.02, thenDragTo: at(0.96, 0.55), withVelocity: .slow, thenHoldForDuration: 0.1)
        sleep(1)
        shot("boxed")
        XCTAssert(app.staticTexts["已选 2 个"].exists)
        app.buttons["更多"].firstMatch.tap()
        sleep(1)
        shot("what can be done")
        app.buttons["转换为子图"].firstMatch.tap()
        sleep(1)
        button("chosen").tap()
        sleep(1)
        shot("a subgraph")
        // the workflow's own menu
        button("workflow").tap()
        sleep(1)
        shot("workflows")
    }

    func testAssets() throws {
        try openRun("leave;tab assets")
        let one = app.buttons.matching(NSPredicate(format: "label ENDSWITH '.png'")).firstMatch
        XCTAssert(one.waitForExistence(timeout: 5))
        one.press(forDuration: 0.9)
        sleep(1)
        shot("a file held")
        at(0.5, 0.95).tap()
        sleep(1)
        one.tap()
        sleep(1)
        at(0.5, 0.5).doubleTap()
        sleep(1)
        shot("near")
        at(0.5, 0.5).doubleTap()
        sleep(1)
        at(0.5, 0.4).press(forDuration: 0.02, thenDragTo: at(0.5, 0.85))
        sleep(1)
        shot("pulled away")
        app.buttons["选择"].firstMatch.tap()
        one.tap()
        sleep(1)
        shot("chosen")
        app.buttons["工作流"].firstMatch.tap()
        sleep(1)
        shot("workflows")
    }
}

extension Walk {
    /// What opens within the panel, and on its side.
    func testPages() throws {
        try openRun("select 2;panel node")
        app.swipeUp()
        app.buttons["slot-in-0"].firstMatch.tap()
        sleep(1)
        shot("partners")
        at(0.5, 0.06).tap()
        XCUIDevice.shared.orientation = .landscapeLeft
        sleep(2)
        shot("on its side")
        XCUIDevice.shared.orientation = .portrait
    }

    func testProvider() {
        app.launchEnvironment["KORAT_SCRIPT"] = "tab settings;go providers"
        app.launch()
        app.staticTexts["OpenAI"].firstMatch.tap()
        sleep(1)
        shot("a provider")
        app.buttons["添加密钥"].firstMatch.tap()
        sleep(1)
        shot("a key")
    }
}
