//! Where elements live. A frame makes a few thousand of them and drops the last frame's, and every call on one takes it by value, so an
//! element is a pointer to memory that goes round: a `Box` whose allocator is a list of the blocks given back.

use std::alloc::{alloc, dealloc, handle_alloc_error, Layout};
use std::cell::UnsafeCell;
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;

/// One size for every kind of element (they differ in the app their handlers take), so that any block does for any of them.
const BLOCK: Layout = match Layout::from_size_align(576, 16) {
    Ok(block) => block,
    Err(_) => panic!("a power of two"),
};
/// How many blocks are held on to: what a large page has twice over. Past that they go back to the system.
const HELD: usize = 6000;

struct Blocks(UnsafeCell<Vec<NonNull<u8>>>);

impl Drop for Blocks {
    fn drop(&mut self) {
        for block in self.0.get_mut().drain(..) {
            // SAFETY: allocated in `take` with this layout, and handed to nobody.
            unsafe { dealloc(block.as_ptr(), BLOCK) }
        }
    }
}

thread_local! {
    static FREE: Blocks = const { Blocks(UnsafeCell::new(Vec::new())) };
}

#[inline]
fn take() -> NonNull<u8> {
    // SAFETY: the list is this thread's, and nothing in here can come back to it while it is borrowed.
    let held = FREE.try_with(|free| unsafe { (*free.0.get()).pop() }).ok().flatten();
    held.unwrap_or_else(fresh)
}

#[cold]
fn fresh() -> NonNull<u8> {
    // SAFETY: the size is not zero.
    NonNull::new(unsafe { alloc(BLOCK) }).unwrap_or_else(|| handle_alloc_error(BLOCK))
}

#[inline]
fn give_back(block: NonNull<u8>) {
    let held = FREE.try_with(|free| {
        // SAFETY: as in `take`; the system's allocator, which growing the list may call, does not come back here.
        let free = unsafe { &mut *free.0.get() };
        let room = free.len() < HELD;
        if room {
            free.push(block);
        }
        room
    });
    if held != Ok(true) {
        // SAFETY: allocated in `fresh` with this layout; its holder is done with it.
        unsafe { dealloc(block.as_ptr(), BLOCK) }
    }
}

pub(super) struct Slot<T>(NonNull<T>, PhantomData<T>);

impl<T> Slot<T> {
    #[inline]
    pub fn new(value: T) -> Self {
        const { assert!(size_of::<T>() <= BLOCK.size() && align_of::<T>() <= BLOCK.align()) };
        let at = take().cast::<T>();
        // SAFETY: a block nobody else has, large enough and aligned for a `T`.
        unsafe { at.write(value) };
        Self(at, PhantomData)
    }

    #[cfg(test)]
    pub fn into_inner(self) -> T {
        let at = std::mem::ManuallyDrop::new(self).0;
        // SAFETY: the value is read once, and `self` will not drop it.
        let value = unsafe { at.read() };
        give_back(at.cast());
        value
    }
}

impl<T> Deref for Slot<T> {
    type Target = T;
    #[inline(always)]
    fn deref(&self) -> &T {
        // SAFETY: holds a `T` from `new` until it is dropped.
        unsafe { self.0.as_ref() }
    }
}

impl<T> DerefMut for Slot<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut T {
        // SAFETY: as in `deref`, and only this points at it.
        unsafe { self.0.as_mut() }
    }
}

impl<T> Drop for Slot<T> {
    #[inline]
    fn drop(&mut self) {
        /// Gives the block back even when dropping the value unwinds.
        struct Back(NonNull<u8>);
        impl Drop for Back {
            fn drop(&mut self) {
                give_back(self.0);
            }
        }
        let _back = Back(self.0.cast());
        // SAFETY: the value is dropped once, here.
        unsafe { self.0.drop_in_place() }
    }
}

#[cfg(test)]
mod tests {
    use std::rc::Rc;

    use super::*;

    #[test]
    fn a_block_goes_round_and_what_was_in_it_is_dropped_once() {
        let seen = Rc::new(());
        let first = Slot::new((seen.clone(), 1u64));
        let at = &raw const *first as usize;
        assert_eq!(Rc::strong_count(&seen), 2);
        drop(first);
        assert_eq!(Rc::strong_count(&seen), 1);
        let second = Slot::new([7u8; 100]);
        assert_eq!(&raw const *second as usize, at, "the same memory, for something else");
        assert_eq!(second.into_inner(), [7u8; 100]);
        let third = Slot::new(seen.clone());
        assert_eq!(&raw const *third as usize, at);
        assert_eq!(Rc::strong_count(&third.into_inner()), 2);
        assert_eq!(Rc::strong_count(&seen), 1);
    }
}
