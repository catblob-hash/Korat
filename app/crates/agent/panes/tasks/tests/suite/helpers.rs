//! Upstream's `lib/pathDisplay.test.ts` and `rollingSlots` from `RollingNumber.test.tsx`.

use agent_pane_tasks::widgets::{elide_path, rolling_slots, RollSlot};

fn within(limit: usize) -> impl FnMut(&str) -> bool {
    move |t: &str| t.chars().count() <= limit
}

fn elide(path: &str, limit: usize) -> String {
    elide_path(path, &mut within(limit))
}

#[test]
fn elides_a_path_the_way_upstream_does() {
    let path = "/Users/someone/Desktop/projects/korat";
    assert_eq!(elide(path, 100), path);
    assert_eq!(elide(path, 14), "/Users/…/korat");
    assert_eq!(elide(path, 23), "/Users/…/projects/korat");
    assert_eq!(elide(path, 30), "/Users/…/projects/korat");
    assert_eq!(elide(path, 31), "/Users/someone/…/projects/korat");
    assert_eq!(elide(path, 36), "/Users/someone/…/projects/korat");
    assert_eq!(elide(path, 12), "/U…s/…/korat");
    assert_eq!(elide(path, 10), "/U…/…/ko…t");
    assert_eq!(elide(path, 2), "/U…/…/k…");
    assert_eq!(elide("C:\\Users\\me\\Documents\\app", 10), "C:\\…\\app");
    assert_eq!(elide("\\\\server\\share\\dir\\sub", 16), "\\\\server\\…\\sub");
    assert_eq!(elide("~/src/app/web", 8), "~/…/web");
    assert_eq!(elide("/srv/www/app/", 11), "/srv/…/app/");
    assert_eq!(elide("/Users/korat", 9), "/U…/korat");
    assert_eq!(elide("/korat", 4), "/k…t");
    assert_eq!(elide("/文档/项目/工作/猫猫项目", 10), "/文档/…/猫猫项目");
}

fn d(from: u8, to: u8) -> RollSlot {
    RollSlot::Digit { from, to }
}

fn g(s: &str) -> RollSlot {
    RollSlot::Glyph(s.to_owned())
}

#[test]
fn pairs_rolling_columns_from_the_right() {
    assert_eq!(rolling_slots("9s", "10s"), [d(1, 1), d(9, 0), g("s")]);
    assert_eq!(rolling_slots("1m23s", "1m24s"), [d(1, 1), g("m"), d(2, 2), d(3, 4), g("s")]);
    assert_eq!(rolling_slots("59s", "1m0s"), [d(1, 1), g("m"), d(9, 0), g("s")]);
    assert_eq!(rolling_slots("1.2k tokens", "1.3k tokens"), [d(1, 1), g("."), d(2, 3), g("k tokens")]);
}
