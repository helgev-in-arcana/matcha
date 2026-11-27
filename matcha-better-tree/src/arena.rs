//! Generational storage. Reserved IDs become observable only after a value is inserted.
//! IDs belong to the arena that issued them; they must not be used with another arena.

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Id {
    index: usize,
    generation: u64,
}

#[cfg(test)]
impl Id {
    pub fn index(self) -> usize {
        self.index
    }

    pub fn generation(self) -> u64 {
        self.generation
    }
}

struct Slot<T> {
    generation: u64,
    state: SlotState<T>,
}

enum SlotState<T> {
    Free { next: Option<usize> },
    Reserved,
    Occupied(T),
}

pub(crate) struct Arena<T> {
    slots: Vec<Slot<T>>,
    first_free: Option<usize>,
}

impl<T> Arena<T> {
    pub fn new() -> Self {
        Self {
            slots: Vec::new(),
            first_free: None,
        }
    }

    /// Reserve an ID without exposing a value or making the slot available to other reserves.
    /// There is no automatic cancellation on early return or panic.
    pub fn reserve(&mut self) -> Id {
        if let Some(index) = self.first_free {
            let slot = &mut self.slots[index];
            let SlotState::Free { next } = slot.state else {
                unreachable!("free list must contain only free slots");
            };
            let generation = slot
                .generation
                .checked_add(1)
                .expect("arena generation exhausted");
            self.first_free = next;
            slot.generation = generation;
            slot.state = SlotState::Reserved;
            Id { index, generation }
        } else {
            let id = Id {
                index: self.slots.len(),
                generation: 0,
            };
            self.slots.push(Slot {
                generation: id.generation,
                state: SlotState::Reserved,
            });
            id
        }
    }

    /// Fill a current reservation. On a stale ID or wrong slot state, return the value unchanged.
    pub fn insert_reserved(&mut self, id: Id, value: T) -> Result<(), T> {
        let Some(state @ SlotState::Reserved) = self.state_mut(id) else {
            return Err(value);
        };
        *state = SlotState::Occupied(value);
        Ok(())
    }

    pub fn get(&self, id: Id) -> Option<&T> {
        let slot = self.slots.get(id.index)?;
        match &slot.state {
            SlotState::Occupied(value) if slot.generation == id.generation => Some(value),
            _ => None,
        }
    }

    pub fn get_mut(&mut self, id: Id) -> Option<&mut T> {
        match self.state_mut(id)? {
            SlotState::Occupied(value) => Some(value),
            _ => None,
        }
    }

    fn state_mut(&mut self, id: Id) -> Option<&mut SlotState<T>> {
        let slot = self.slots.get_mut(id.index)?;
        (slot.generation == id.generation).then_some(&mut slot.state)
    }

    /// Remove only an occupied value.
    pub fn remove(&mut self, id: Id) -> Option<T> {
        let next = self.first_free;
        let state = self.state_mut(id)?;
        if !matches!(state, SlotState::Occupied(_)) {
            return None;
        }
        let SlotState::Occupied(value) = std::mem::replace(state, SlotState::Free { next }) else {
            unreachable!("only an occupied slot is removed")
        };
        self.first_free = Some(id.index);
        Some(value)
    }

    /// Drop all values and cancel all reservations, preserving generations and storage capacity.
    pub fn clear(&mut self) {
        let len = self.slots.len();
        for (index, slot) in self.slots.iter_mut().enumerate() {
            slot.state = SlotState::Free {
                next: (index + 1 < len).then_some(index + 1),
            };
        }
        self.first_free = (len != 0).then_some(0);
    }

    /// Iterate live values in slot order, excluding free and reserved slots.
    #[cfg(test)]
    pub fn iter(&self) -> impl Iterator<Item = (Id, &T)> {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(index, slot)| match &slot.state {
                SlotState::Occupied(value) => Some((
                    Id {
                        index,
                        generation: slot.generation,
                    },
                    value,
                )),
                _ => None,
            })
    }

    /// Mutably iterate live values, excluding free and reserved slots.
    pub fn values_mut(&mut self) -> impl Iterator<Item = &mut T> {
        self.slots
            .iter_mut()
            .filter_map(|slot| match &mut slot.state {
                SlotState::Occupied(value) => Some(value),
                _ => None,
            })
    }
}

#[cfg(test)]
mod tests;
