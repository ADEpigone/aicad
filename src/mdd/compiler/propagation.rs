//! The propagation of the properties after a change: the incremental passes, the full passes,
//! and the removal of nodes left without a path.

use super::*;

/// Deactivates `node` and all its listed edges, then removes in turn every neighbour left without
/// an active parent or child, since such a node is on no root-to-sink path. Does nothing if the
/// node is already inactive. The deactivated edges stay listed until the next compaction.
pub(super) fn remove_node(mdd: &mut LayeredMdd, node: NodeIndex) {
    if !mdd[node].is_active() {
        return;
    }
    mdd.deactivate_node(node);
    for i in 0..mdd[node].number_listed_parents() {
        let edge = mdd[node].parent_edge_at(i);
        let parent = mdd[edge].from();
        mdd.deactivate_edge(edge);
        if mdd[parent].number_children() == 0 {
            remove_node(mdd, parent);
        }
    }
    for i in 0..mdd[node].number_listed_children() {
        let edge = mdd[node].child_edge_at(i);
        let child = mdd[edge].to();
        mdd.deactivate_edge(edge);
        if mdd[child].number_parents() == 0 {
            remove_node(mdd, child);
        }
    }
}

impl Compiler {
    /// Recomputes every node's top-down and bottom-up constraint properties, then removes any
    /// edge that `is_assignment_invalid` rules out given the freshly recomputed properties on
    /// both of its endpoints.
    ///
    /// The two passes must run in this order: bottom-up filtering compares a node's *already
    /// up to date* top-down property against its child's freshly-computed bottom-up property,
    /// so the top-down pass has to be complete first.
    pub(crate) fn propagate_constraints(&mut self) {
        self.update_top_down_properties();
        self.update_bottom_up_properties_and_filter_edges();
        // Every row may have changed: the full passes do not report which.
        for hashes in &mut self.row_hashes {
            hashes.fill(UNKNOWN_HASH);
        }
    }

    /// Recomputes the top-down properties of the flagged nodes, layer by layer from `start_layer`
    /// (but at least the first layer after the root), and filters the edges that leave the nodes
    /// whose property changed. Flags the children of a changed node for the next layer, and the
    /// node itself for `update_bottom_up`. Stops at the first layer where no node changed and none is flagged in the next one.
    /// Returns the deepest layer where one did. See the module documentation.
    pub(super) fn update_top_down(&mut self, start_layer: usize) -> usize {
        let mut deepest_changed_layer = start_layer.max(1) - 1;
        for layer in start_layer.max(1)..self.mdd.nodes.len() {
            let mut any_changed = false;
            for index in 0..self.mdd.nodes[layer].len() {
                let target = NodeIndex(layer, index);
                if !self.mdd[target].is_property_flag() {
                    continue;
                }
                self.mdd[target].unset_property_flag();
                if !self.mdd[target].is_active() {
                    continue;
                }
                let mut changed = false;
                for kind in &mut self.groups {
                    changed |= group!(mut kind, |group| group.fold_parents(&self.mdd, target));
                }
                if !changed {
                    continue;
                }
                self.row_hashes[layer][index] = UNKNOWN_HASH;
                any_changed = true;
                deepest_changed_layer = deepest_changed_layer.max(layer);
                if layer < self.mdd.nodes.len() - 1 {
                    let mut children_before = std::mem::take(&mut self.neighbours);
                    children_before.clear();
                    children_before.extend(
                        self.mdd
                            .active_children(target)
                            .map(|edge| self.mdd[edge].to()),
                    );
                    for kind in &self.groups {
                        group!(kind, |group| {
                            group.filter(&mut self.mdd, target, &group.top_down_filters[layer])
                        });
                    }
                    for &child in &children_before {
                        if self.mdd[child].is_active() {
                            self.mdd[child].set_property_flag();
                        }
                    }
                    self.neighbours = children_before;
                }
                self.mdd[target].set_property_flag();
            }
            if !any_changed && !self.has_flagged_node(layer + 1) {
                break;
            }
        }
        deepest_changed_layer
    }

    /// Recomputes the bottom-up properties of the flagged nodes, layer by layer upwards from
    /// `start_layer` (at most the layer before the sink), and filters the edges that leave them.
    /// Flags the parents of a node whose property changed, or that was removed. Stops at the first
    /// layer where no node changed and none is flagged in the next one. See the module
    /// documentation.
    pub(super) fn update_bottom_up(&mut self, start_layer: usize) {
        for layer in (0..=start_layer.min(self.mdd.nodes.len() - 2)).rev() {
            let mut any_changed = false;
            for index in 0..self.mdd.nodes[layer].len() {
                let target = NodeIndex(layer, index);
                if !self.mdd[target].is_property_flag() {
                    continue;
                }
                self.mdd[target].unset_property_flag();
                if !self.mdd[target].is_active() {
                    continue;
                }
                let mut changed = false;
                for kind in &mut self.groups {
                    changed |= group!(mut kind, |group| group.fold_children(&self.mdd, target));
                }
                if changed {
                    self.row_hashes[layer][index] = UNKNOWN_HASH;
                }
                let mut parents_before = std::mem::take(&mut self.neighbours);
                parents_before.clear();
                if layer > 0 {
                    parents_before.extend(
                        self.mdd
                            .active_parents(target)
                            .map(|edge| self.mdd[edge].from()),
                    );
                }
                for kind in &self.groups {
                    group!(kind, |group| {
                        group.filter(&mut self.mdd, target, &group.bottom_up_filters[layer])
                    });
                }
                let target_removed = !self.mdd[target].is_active();
                if changed || target_removed {
                    any_changed = true;
                    for &parent in &parents_before {
                        if self.mdd[parent].is_active() {
                            self.mdd[parent].set_property_flag();
                        }
                    }
                }
                self.neighbours = parents_before;
            }
            if !any_changed && (layer == 0 || !self.has_flagged_node(layer - 1)) {
                break;
            }
        }
    }

    /// Whether a node of `layer` is flagged for a property update. False beyond the last layer.
    pub(super) fn has_flagged_node(&self, layer: usize) -> bool {
        self.mdd
            .nodes
            .get(layer)
            .is_some_and(|nodes| nodes.iter().any(|node| node.is_property_flag()))
    }

    /// Recomputes `top_down_properties` for every layer but the root (layer 0), whose top-down
    /// property is permanently `empty_property()` - see `add_node`.
    pub(super) fn update_top_down_properties(&mut self) {
        for layer in 1..self.mdd.nodes.len() {
            for i in 0..self.mdd.nodes[layer].len() {
                if !self.mdd.nodes[layer][i].is_active() {
                    continue;
                }
                let target = NodeIndex(layer, i);
                for kind in &mut self.groups {
                    group!(mut kind, |group| group.fold_parents(&self.mdd, target));
                }
            }
        }
    }

    /// Recomputes `bottom_up_properties` for every layer but the sink, whose bottom-up property
    /// is permanently `empty_property()`. Once a node's bottom-up property (and its children's,
    /// since the pass runs layer by layer from the sink up) is up to date, edges out of it are
    /// filtered against the constraints in scope at that layer.
    pub(super) fn update_bottom_up_properties_and_filter_edges(&mut self) {
        for layer in (0..self.mdd.nodes.len() - 1).rev() {
            for node_index in 0..self.mdd.nodes[layer].len() {
                let target = NodeIndex(layer, node_index);
                if !self.mdd[target].is_active() {
                    continue;
                }
                // Constraint by constraint, in their order: the filtering of one constraint
                // removes children that the folds of the next ones then no longer see.
                for position in 0..self.full_pass[layer].len() {
                    let (group_index, member) = self.locate[self.full_pass[layer][position].0];
                    group!(mut &mut self.groups[group_index], |group| {
                        group.full_pass_member(&mut self.mdd, target, member as u32)
                    });
                }
            }
        }
    }

    /// Recomputes properties of nodes impacted by a merge operation. When merging nodes, their
    /// properties are merge using the relaxation operators (when they are not equivalent);
    /// however, this changes the properties of the nodes above and below them in the diagram.
    /// Propagating constraint on these tighter properties may lead to unwanted edge removal and
    /// lead to loss of solutions.
    pub(super) fn repair_after_merges(&mut self, took_over: &[NodeIndex]) {
        let took_over: Vec<NodeIndex> = took_over
            .iter()
            .copied()
            .filter(|&node| self.mdd[node].is_active())
            .collect();
        let (Some(first), Some(last)) = (
            took_over.iter().map(|node| node.layer()).min(),
            took_over.iter().map(|node| node.layer()).max(),
        ) else {
            return;
        };
        for &node in &took_over {
            for edge in self.mdd[node].iter_children().collect::<Vec<_>>() {
                let child = self.mdd[edge].to();
                if self.mdd[edge].is_active() && self.mdd[child].is_active() {
                    self.mdd[child].set_property_flag();
                }
            }
        }
        let deepest_changed = self.update_top_down(first + 1).max(last);
        for &node in &took_over {
            if !self.mdd[node].is_active() {
                continue;
            }
            self.mdd[node].set_property_flag();
            for edge in self.mdd[node].iter_parents().collect::<Vec<_>>() {
                let parent = self.mdd[edge].from();
                if self.mdd[edge].is_active() && self.mdd[parent].is_active() {
                    self.mdd[parent].set_property_flag();
                }
            }
        }
        self.update_bottom_up(deepest_changed);
    }
}
