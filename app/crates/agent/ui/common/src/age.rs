//! How long ago something happened, as a list says it.

use chrono::{DateTime, Datelike, Duration, Local as LocalTime, TimeZone};
use agent_client::prelude::*;

const MINUTE: i64 = 60_000;
const HOUR: i64 = 60 * MINUTE;
const DAY: i64 = 24 * HOUR;

fn start_of_day(moment: DateTime<LocalTime>) -> DateTime<LocalTime> {
    let midnight = moment.date_naive().and_hms_opt(0, 0, 0).expect("midnight exists as a time of day");
    // A midnight the clocks skip is the first moment of that day instead.
    LocalTime.from_local_datetime(&midnight).earliest().unwrap_or(moment)
}

/// How long ago something was last touched, as coarsely as a glance needs: minutes, hours, days, and past a week the date itself, which
/// is easier to place than "23 days ago".
///
/// Within a day it counts elapsed time; beyond that it counts midnights, the way "yesterday" is meant: 26 hours before one in the
/// morning is the day before yesterday. Both are in epoch milliseconds.
pub fn age_label(then: i64, now: i64) -> String {
    let Some(then) = LocalTime.timestamp_millis_opt(then).single() else { return String::new() };
    let now_at = LocalTime.timestamp_millis_opt(now).single().unwrap_or_else(LocalTime::now);
    // A clock that moved back must not read as something from the future.
    let elapsed = (now - then.timestamp_millis()).max(0);
    if elapsed < MINUTE {
        return t("刚刚", "Just now").to_owned();
    }
    if elapsed < HOUR {
        let count = elapsed / MINUTE;
        return tf("{count} 分钟前", "{count} min ago", &[("count", &count)]);
    }
    // Rounded, because a day that changes the clocks is not 24 hours long, and on the one that runs to 25, a full day's hours can
    // pass without a midnight, which is still today.
    let between = start_of_day(now_at) - start_of_day(then);
    let days = (between + Duration::hours(12)).num_days();
    if elapsed < DAY || days < 1 {
        let count = elapsed / HOUR;
        return tf("{count} 小时前", "{count} {count|hour|hours} ago", &[("count", &count)]);
    }
    if days == 1 {
        return t("昨天", "Yesterday").to_owned();
    }
    if days < 7 {
        return tf("{count} 天前", "{count} days ago", &[("count", &days)]);
    }
    let l = agent_client::i18n::current();
    if then.year() == now_at.year() { l.day(then.month(), then.day()) } else { l.date(then.year(), then.month(), then.day()) }
}
