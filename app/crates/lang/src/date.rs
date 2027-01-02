//! Dates and times, as each language's file has them (`@date`, `@day`, `@month`, `@hour`, `@moment`, `@months`).

use std::fmt::Display;

use crate::Lang;

impl Lang {
    /// A form of the file's, English's where it has none.
    fn form_of(self, what: &str) -> (Lang, &'static str) {
        match self.words().about(what) {
            Some(form) => (self, form),
            None => (Lang::EN, Lang::EN.words().about(what).unwrap_or_default()),
        }
    }

    fn put(self, what: &str, params: &[(&str, &dyn Display)]) -> String {
        let (l, form) = self.form_of(what);
        crate::fill(l, form, params)
    }

    /// A month's short name.
    fn month_name(self, month: u32) -> &'static str {
        self.form_of("months").1.split_whitespace().nth(month.max(1) as usize - 1).unwrap_or_default()
    }

    /// A date with its year.
    pub fn date(self, year: i32, month: u32, day: u32) -> String {
        self.put("date", &[("year", &year), ("month", &month), ("name", &self.month_name(month)), ("day", &day)])
    }

    /// A date of this year.
    pub fn day(self, month: u32, day: u32) -> String {
        self.put("day", &[("month", &month), ("name", &self.month_name(month)), ("day", &day)])
    }

    /// A month of a year.
    pub fn month(self, year: i32, month: u32) -> String {
        self.put("month", &[("year", &year), ("month", &month), ("name", &self.month_name(month))])
    }

    /// An hour of the day.
    pub fn hour(self, hour: u32) -> String {
        let (half, twelve) = twelve(hour);
        self.put("hour", &[("hour", &hour), ("twelve", &twelve), ("half", &half)])
    }

    /// A day and the time on it, in numbers.
    pub fn moment(self, (month, day): (u32, u32), (hour, minute, second): (u32, u32, u32)) -> String {
        let (half, twelve) = twelve(hour);
        let two = |n: u32| format!("{n:02}");
        self.put("moment", &[("month", &month), ("day", &day), ("hour", &two(hour)), ("twelve", &two(twelve)), ("half", &half), ("minute", &two(minute)), ("second", &two(second))])
    }
}

fn twelve(hour: u32) -> (&'static str, u32) {
    (if hour < 12 { "AM" } else { "PM" }, if hour % 12 == 0 { 12 } else { hour % 12 })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dates_are_as_their_language_has_them() {
        let all = |l: Lang| [l.date(2026, 8, 3), l.day(12, 31), l.month(2026, 1), l.hour(0), l.hour(15), l.moment((8, 3), (13, 5, 9))];
        assert_eq!(all(Lang::EN), ["Aug 3, 2026", "Dec 31", "Jan 2026", "12 AM", "3 PM", "8/3, 01:05:09 PM"]);
        assert_eq!(all(Lang::ZH), ["2026年8月3日", "12月31日", "2026年1月", "0 时", "15 时", "8/3 13:05:09"]);
    }
}
