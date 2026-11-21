//! A single cached result, independent of UI phases, propagation, and resource preparation.

pub(super) struct Cache<K, V> {
    entry: Option<(K, V)>,
}

impl<K, V> Default for Cache<K, V> {
    fn default() -> Self {
        Self { entry: None }
    }
}

impl<K, V> Cache<K, V> {
    /// Publish a successfully computed value with the input that produced it.
    pub fn store(&mut self, key: K, value: V) {
        self.entry = Some((key, value));
    }

    pub fn invalidate(&mut self) {
        self.entry = None;
    }

    pub fn invalidate_if(&mut self, predicate: impl FnOnce(&V) -> bool) -> bool {
        self.entry.take_if(|(_, value)| predicate(value)).is_some()
    }

    pub fn get_if(&self, matches: impl FnOnce(&K, &V) -> bool) -> Option<&V> {
        let (key, value) = self.entry.as_ref()?;
        matches(key, value).then_some(value)
    }

    pub fn key(&self) -> Option<&K> {
        self.entry.as_ref().map(|(key, _)| key)
    }

    pub fn value_mut(&mut self) -> Option<&mut V> {
        self.entry.as_mut().map(|(_, value)| value)
    }

    #[cfg(test)]
    pub fn value(&self) -> Option<&V> {
        self.entry.as_ref().map(|(_, value)| value)
    }
}

impl<K: PartialEq, V> Cache<K, V> {
    pub fn get(&self, key: &K) -> Option<&V> {
        self.get_if(|stored_key, _| stored_key == key)
    }

    /// Reuse a matching entry unless refresh is requested. Failure preserves the previous
    /// key and value, which remain reusable only for their original input.
    pub fn get_or_try_insert_with<E>(
        &mut self,
        key: K,
        refresh: bool,
        create: impl FnOnce() -> Result<V, E>,
    ) -> Result<&V, E> {
        if refresh || self.get(&key).is_none() {
            self.store(key, create()?);
        }
        Ok(&self
            .entry
            .as_ref()
            .expect("cache populated after successful generation")
            .1)
    }
}
