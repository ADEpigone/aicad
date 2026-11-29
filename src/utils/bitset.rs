//! A fixed-capacity set of small integers, stored one bit per element.
//!
//! # Meaning
//!
//! `Bitset::new(n)` holds the elements $0, \dots, n - 1$; it starts empty (all bits to 0).
//! Membership and insertion address a single element, the set operations work word by word:
//! [`union`](Bitset::union) and [`intersect`](Bitset::intersect) update `self` in place,
//! [`size_union`](Bitset::size_union) counts $|A \cup B|$ without building the union, and the
//! `*_with_and_bit` variants combine with `other` extended by one extra element. There is no
//! removal.
//!
//! Both operands of a set operation must have been created with the same `n`. Using an element
//! of $n$ or more, or combining sets of different sizes, results in a runtime error. The storage
//! is made of whole 64-bit words, so an element below the next multiple of 64 is not rejected,
//! and one beyond it panics.
//!
//! [`reset`](Bitset::reset) sets every *word* to the given value, not every element: `reset(0)`
//! empties the set and `reset(!0)` sets all bits of the last word too, including those at $n$ and
//! above.
//!
//! # How it works
//!
//! Element $e$ lives in bit $e \bmod 64$ of word $\lfloor e / 64 \rfloor$. Sizes up to 64
//! fit in one word, kept inline in the enum; larger ones use a vector of words. Both are viewed as
//! a slice of words, so every operation is the same loop over words whatever the representation.
//!
//! # Design notes
//!
//! - **One word is stored inline.** Constraints keep a bitset in the property of every node of
//!   the diagram, and they are often small (the values of a domain, the states of an automaton),
//!   so avoiding a heap allocation per node matters more than a uniform representation.
//! - **Equality and hashing look at the words.** Two bitsets are equal exactly when they have the
//!   same storage class and the same words, which is what lets properties be compared and used as
//!   merge keys.

use std::hash::Hash;

/// A set of small non-negative integers, stored as bits in 64-bit words.
///
/// A set that fits in one word is kept inline; a larger one is a vector of words. Which one a set
/// uses depends only on the capacity given to [`Bitset::new`].
#[derive(Clone, Debug, PartialEq, Eq, Hash, deepsize::DeepSizeOf)]
pub(crate) enum Bitset {
    /// A capacity of at most 64: the single word, without a heap allocation.
    Inline(u64),
    /// A larger capacity: one word per 64 elements. A boxed slice rather than a `Vec`: the
    /// capacity never changes, and the set stays two words wide (properties are stored by the
    /// million, see `mdd::compiler`).
    Heap(Box<[u64]>),
}

impl Bitset {
    /// The empty set able to hold the elements `0..n`.
    pub(crate) fn new(n: usize) -> Self {
        let number_words = n.div_ceil(64).max(1);
        if number_words == 1 {
            Self::Inline(0)
        } else {
            Self::Heap(vec![0; number_words].into_boxed_slice())
        }
    }

    /// The words of the set, lowest elements first.
    fn words(&self) -> &[u64] {
        match self {
            Bitset::Inline(w) => std::slice::from_ref(w),
            Bitset::Heap(v) => v,
        }
    }

    /// The words of the set, mutably.
    fn words_mut(&mut self) -> &mut [u64] {
        match self {
            Bitset::Inline(w) => std::slice::from_mut(w),
            Bitset::Heap(v) => v,
        }
    }

    /// Whether `element` is in the set. Panics if it is beyond the capacity (rounded up to a
    /// multiple of 64).
    pub(crate) fn contains(&self, element: usize) -> bool {
        // The inline case first: one word, no slice to build. Same panics as the general case.
        if let Bitset::Inline(word) = self {
            assert!(
                element < 64,
                "element {element} beyond the capacity of the set"
            );
            return *word & (1 << element) != 0;
        }
        let word = element / 64;
        let shift = element % 64;
        self.words()[word] & (1 << shift) != 0
    }

    /// Whether the set is exactly `{element}`. For an inline set this is one comparison, where
    /// `contains(element) && size() == 1` is a test and a popcount.
    pub(crate) fn is_singleton(&self, element: usize) -> bool {
        match self {
            Bitset::Inline(word) => element < 64 && *word == 1 << element,
            Bitset::Heap(words) => {
                let (index, shift) = (element / 64, element % 64);
                index < words.len()
                    && words
                        .iter()
                        .enumerate()
                        .all(|(i, &word)| word == if i == index { 1 << shift } else { 0 })
            }
        }
    }

    /// Adds `element` to the set. Panics if it is beyond the capacity (rounded up to a multiple of
    /// 64).
    pub(crate) fn insert(&mut self, element: usize) {
        if let Bitset::Inline(word) = self {
            assert!(
                element < 64,
                "element {element} beyond the capacity of the set"
            );
            *word |= 1 << element;
            return;
        }
        let word = element / 64;
        let shift = element % 64;
        self.words_mut()[word] |= 1 << shift;
    }

    /// The number of elements in the set.
    pub(crate) fn size(&self) -> usize {
        if let Bitset::Inline(word) = self {
            return word.count_ones() as usize;
        }
        self.words()
            .iter()
            .map(|word| word.count_ones())
            .sum::<u32>() as usize
    }

    /// The number of elements in the union of `self` and `other`, without building it. The two
    /// must have the same capacity.
    pub(crate) fn size_union(&self, other: &Bitset) -> usize {
        let other_words = other.words();
        self.words()
            .iter()
            .copied()
            .enumerate()
            .map(|(i, word)| (word | other_words[i]).count_ones())
            .sum::<u32>() as usize
    }

    /// Replaces `self` by its union with `other`. The two must have the same capacity.
    pub(crate) fn union(&mut self, other: &Bitset) {
        if let (Bitset::Inline(word), Bitset::Inline(other_word)) = (&mut *self, other) {
            *word |= *other_word;
            return;
        }
        let other_words = other.words();
        let words = self.words_mut();
        debug_assert!(words.len() == other_words.len());
        for word in 0..words.len() {
            words[word] |= other_words[word]
        }
    }

    /// Replaces `self` by the union of `other` and the single element `bit`.
    pub(crate) fn union_with_and_bit(&mut self, other: &Bitset, bit: usize) {
        let bit_word = bit / 64;
        let bit_mask = 1u64 << (bit % 64);
        let other_words = other.words();
        for (i, (word, other_word)) in self
            .words_mut()
            .iter_mut()
            .zip(other_words.iter())
            .enumerate()
        {
            let extra = if i == bit_word { bit_mask } else { 0 };
            *word |= other_word | extra;
        }
    }

    /// Replaces `self` by its intersection with `other`. The two must have the same capacity.
    pub(crate) fn intersect(&mut self, other: &Bitset) {
        if let (Bitset::Inline(word), Bitset::Inline(other_word)) = (&mut *self, other) {
            *word &= *other_word;
            return;
        }
        let other_words = other.words();
        let words = self.words_mut();
        debug_assert!(words.len() == other_words.len());
        for word in 0..words.len() {
            words[word] &= other_words[word]
        }
    }

    /// Replaces `self` by its intersection with the union of `other` and the single element
    /// `bit`.
    pub(crate) fn intersect_with_and_bit(&mut self, other: &Bitset, bit: usize) {
        let bit_word = bit / 64;
        let bit_mask = 1u64 << (bit % 64);
        let other_words = other.words();
        for (i, (word, other_word)) in self
            .words_mut()
            .iter_mut()
            .zip(other_words.iter())
            .enumerate()
        {
            let extra = if i == bit_word { bit_mask } else { 0 };
            *word &= other_word | extra;
        }
    }

    /// Makes the set able to hold the elements `0..n`, as [`Bitset::new`] would, then sets every
    /// word to `value`. Keeps the allocation when the number of words is already right.
    pub(crate) fn reset_for(&mut self, n: usize, value: u64) {
        if let Bitset::Inline(word) = self
            && n <= 64
        {
            *word = value;
            return;
        }
        if self.words().len() != n.div_ceil(64).max(1) {
            *self = Self::new(n);
        }
        self.reset(value);
    }

    /// Sets every word to `value`: 0 empties the set, `u64::MAX` fills every bit of its words.
    pub(crate) fn reset(&mut self, value: u64) {
        // A single word is a store, not a call to `memset`.
        if let Bitset::Inline(word) = self {
            *word = value;
            return;
        }
        for word in self.words_mut().iter_mut() {
            *word = value;
        }
    }

    /// The words of the set by value, lowest elements first.
    pub(crate) fn iter(&self) -> impl Iterator<Item = u64> {
        self.words().iter().copied()
    }

    /// The elements of the set, in increasing order. Costs one step per element and one per
    /// word, not one per possible element: each step reads the lowest set bit of the word
    /// (`trailing_zeros`) and clears it.
    pub(crate) fn ones(&self) -> impl Iterator<Item = usize> + '_ {
        self.words().iter().enumerate().flat_map(|(index, &word)| {
            let mut rest = word;
            std::iter::from_fn(move || {
                if rest == 0 {
                    return None;
                }
                let bit = rest.trailing_zeros() as usize;
                rest &= rest - 1;
                Some(index * 64 + bit)
            })
        })
    }
}

impl std::fmt::Display for Bitset {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for word in self.words().iter() {
            write!(f, " {:b}", word)?;
        }
        write!(f, "")
    }
}

#[cfg(test)]
mod test_bitset {

    use super::Bitset;

    #[test]
    pub fn test_new_is_inline_for_small_n() {
        let b = Bitset::new(8);
        assert!(matches!(b, Bitset::Inline(_)));
    }

    #[test]
    pub fn test_new_is_inline_for_n_64() {
        let b = Bitset::new(64);
        assert!(matches!(b, Bitset::Inline(_)));
    }

    #[test]
    pub fn test_new_is_heap_for_n_65() {
        let b = Bitset::new(65);
        assert!(matches!(b, Bitset::Heap(_)));
    }

    #[test]
    pub fn test_new_with_zero_elements_is_inline() {
        let b = Bitset::new(0);
        assert!(matches!(b, Bitset::Inline(_)));
    }

    #[test]
    pub fn test_the_last_element_of_a_full_word_and_of_the_next_one_fit() {
        let mut inline = Bitset::new(64);
        inline.insert(63);
        assert!(inline.contains(63));
        let mut heap = Bitset::new(65);
        heap.insert(64);
        assert!(heap.contains(64));
    }

    #[test]
    pub fn test_new_is_heap_for_large_n() {
        let b = Bitset::new(200);
        assert!(matches!(b, Bitset::Heap(_)));
    }

    #[test]
    pub fn test_insert_and_contains_inline() {
        let mut b = Bitset::new(8);
        assert!(!b.contains(3));
        b.insert(3);
        assert!(b.contains(3));
        assert!(!b.contains(4));
    }

    #[test]
    pub fn test_insert_and_contains_heap_within_first_word() {
        let mut b = Bitset::new(200);
        b.insert(5);
        assert!(b.contains(5));
        assert!(!b.contains(6));
    }

    #[test]
    pub fn test_insert_and_contains_heap_crosses_word_boundary() {
        let mut b = Bitset::new(200);
        b.insert(64);
        b.insert(130);
        assert!(b.contains(64));
        assert!(b.contains(130));
        assert!(!b.contains(63));
        assert!(!b.contains(65));
    }

    #[test]
    pub fn test_size_inline() {
        let mut b = Bitset::new(8);
        assert_eq!(b.size(), 0);
        b.insert(0);
        b.insert(5);
        b.insert(7);
        assert_eq!(b.size(), 3);
    }

    #[test]
    fn is_singleton_is_contains_and_size_one() {
        for n in [10, 64, 200] {
            let sets: Vec<Vec<usize>> = vec![
                vec![],
                vec![3],
                vec![63],
                vec![3, 9],
                vec![70],
                vec![0, 150],
                vec![199],
            ];
            for elements in sets {
                if elements.iter().any(|&e| e >= n) {
                    continue;
                }
                let mut b = Bitset::new(n);
                for &e in &elements {
                    b.insert(e);
                }
                for probe in [0, 3, 9, 63, 70, 150, 199].into_iter().filter(|&p| p < n) {
                    assert_eq!(
                        b.is_singleton(probe),
                        b.contains(probe) && b.size() == 1,
                        "capacity {n}, set {elements:?}, element {probe}"
                    );
                }
            }
        }
    }

    #[test]
    fn ones_lists_the_elements_in_order() {
        for n in [10, 64, 200] {
            let mut b = Bitset::new(n);
            assert_eq!(b.ones().count(), 0);
            let elements: Vec<usize> = [0, 3, 9, 63, 64, 150, 199]
                .into_iter()
                .filter(|&e| e < n)
                .collect();
            for &e in &elements {
                b.insert(e);
            }
            assert_eq!(b.ones().collect::<Vec<_>>(), elements, "capacity {n}");
        }
    }

    #[test]
    pub fn test_size_heap() {
        let mut b = Bitset::new(200);
        b.insert(1);
        b.insert(64);
        b.insert(150);
        assert_eq!(b.size(), 3);
    }

    #[test]
    pub fn test_size_union_inline() {
        let mut a = Bitset::new(8);
        let mut b = Bitset::new(8);
        a.insert(1);
        a.insert(2);
        b.insert(2);
        b.insert(3);
        assert_eq!(a.size_union(&b), 3);
    }

    #[test]
    pub fn test_size_union_heap() {
        let mut a = Bitset::new(200);
        let mut b = Bitset::new(200);
        a.insert(1);
        a.insert(150);
        b.insert(150);
        b.insert(160);
        assert_eq!(a.size_union(&b), 3);
    }

    #[test]
    pub fn test_union_inline() {
        let mut a = Bitset::new(8);
        let mut b = Bitset::new(8);
        a.insert(1);
        b.insert(2);
        a.union(&b);
        assert!(a.contains(1));
        assert!(a.contains(2));
        assert_eq!(a.size(), 2);
    }

    #[test]
    pub fn test_union_heap() {
        let mut a = Bitset::new(200);
        let mut b = Bitset::new(200);
        a.insert(10);
        b.insert(140);
        a.union(&b);
        assert!(a.contains(10));
        assert!(a.contains(140));
        assert_eq!(a.size(), 2);
    }

    #[test]
    pub fn test_intersect_inline() {
        let mut a = Bitset::new(8);
        let mut b = Bitset::new(8);
        a.insert(1);
        a.insert(2);
        b.insert(2);
        b.insert(3);
        a.intersect(&b);
        assert!(!a.contains(1));
        assert!(a.contains(2));
        assert!(!a.contains(3));
        assert_eq!(a.size(), 1);
    }

    #[test]
    pub fn test_intersect_heap() {
        let mut a = Bitset::new(200);
        let mut b = Bitset::new(200);
        a.insert(10);
        a.insert(140);
        b.insert(140);
        b.insert(190);
        a.intersect(&b);
        assert!(!a.contains(10));
        assert!(a.contains(140));
        assert!(!a.contains(190));
    }

    #[test]
    pub fn test_union_with_and_bit_inline() {
        let mut a = Bitset::new(8);
        let b = Bitset::new(8);
        a.union_with_and_bit(&b, 5);
        assert!(a.contains(5));
        assert_eq!(a.size(), 1);
    }

    #[test]
    pub fn test_union_with_and_bit_heap() {
        let mut a = Bitset::new(200);
        let mut b = Bitset::new(200);
        b.insert(10);
        a.union_with_and_bit(&b, 140);
        assert!(a.contains(10));
        assert!(a.contains(140));
        assert_eq!(a.size(), 2);
    }

    #[test]
    pub fn test_intersect_with_and_bit_inline() {
        let mut a = Bitset::new(8);
        a.insert(3);
        a.insert(5);
        let b = Bitset::new(8);
        a.intersect_with_and_bit(&b, 5);
        assert!(!a.contains(3));
        assert!(a.contains(5));
    }

    #[test]
    pub fn test_intersect_with_and_bit_heap() {
        let mut a = Bitset::new(200);
        a.insert(10);
        a.insert(140);
        let b = Bitset::new(200);
        a.intersect_with_and_bit(&b, 140);
        assert!(!a.contains(10));
        assert!(a.contains(140));
    }

    #[test]
    pub fn test_reset_inline() {
        let mut b = Bitset::new(8);
        b.insert(3);
        b.reset(0);
        assert!(!b.contains(3));
        assert_eq!(b.size(), 0);
    }

    #[test]
    pub fn test_reset_heap() {
        let mut b = Bitset::new(200);
        b.insert(10);
        b.insert(140);
        b.reset(0);
        assert_eq!(b.size(), 0);
    }

    #[test]
    pub fn test_iter_word_count_inline() {
        let b = Bitset::new(8);
        assert_eq!(b.iter().count(), 1);
    }

    #[test]
    pub fn test_iter_word_count_heap() {
        let b = Bitset::new(200);
        assert_eq!(b.iter().count(), 4);
    }

    #[test]
    pub fn test_clone_and_eq() {
        let mut a = Bitset::new(200);
        a.insert(10);
        a.insert(140);
        let b = a.clone();
        assert_eq!(a, b);
    }

    #[test]
    pub fn test_display_does_not_panic() {
        let mut b = Bitset::new(200);
        b.insert(10);
        let _ = format!("{}", b);
    }
}
