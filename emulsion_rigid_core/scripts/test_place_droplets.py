"""Tests for moving the two droplets to contact.

Run from the example directory with `python -m unittest discover scripts`; needs only
numpy. The geometry is checked on synthetic droplets, so no GSD file is required.
"""

import os
import unittest

import numpy as np

from place_droplets import (closest_binder_pair, contact_distances, contact_separation,
                            default_gap, droplet_members, minimum_safe_separation, place,
                            place_at_bonding_distance, worst_margin, wrap_into_box)

#: A droplet as the generator writes it: the core first, then anchors, then binders.
RADIUS = 10.0
SHELL = RADIUS + 1.0

#: Distance at which each pair's potential turns on, keyed by sorted type pair, as
#: params/pairs.json gives it: the core is large and its shell particles sit outside it.
CONTACTS = {
    ("centerC", "centerC"): 20.2,
    ("anchor", "centerC"): 11.5,
    ("centerC", "patchA"): 11.5,
    ("anchor", "anchor"): 1.12,
    ("anchor", "patchA"): 1.12,
    ("patchA", "patchA"): 1.12,
}


def droplet(center, n_anchors=6):
    """Return positions for one droplet centred at `center`, core first.

    center: the droplet's centre.
    n_anchors: anchors on its surface, each carrying one binder further out.
    """
    angles = np.linspace(0.0, 2.0 * np.pi, n_anchors, endpoint=False)
    ring = np.stack([np.cos(angles), np.sin(angles), np.zeros_like(angles)], axis=1)
    return np.vstack([np.asarray(center, dtype=float),
                      center + RADIUS * ring,
                      center + SHELL * ring])


def two_droplets(first, second, n_anchors=6):
    """Return (positions, typeid, types) for two droplets at the given centres.

    first, second: the droplet centres.
    n_anchors: anchors per droplet.
    """
    positions = np.vstack([droplet(first, n_anchors), droplet(second, n_anchors)])
    per = 1 + 2 * n_anchors
    typeid = np.array(([0] + [1] * n_anchors + [2] * n_anchors) * 2)
    assert len(typeid) == 2 * per
    return positions, typeid, ["centerC", "anchor", "patchA"]


def contiguous_bonds(n_anchors):
    """Return (groups, typeid, types) of the static bonds of two_droplets.

    Each droplet's core bonds to its anchors and each anchor to its binder.

    n_anchors: anchors per droplet.
    """
    per = 1 + 2 * n_anchors
    groups, typeid = [], []
    for base in (0, per):
        for i in range(n_anchors):
            groups.append([base, base + 1 + i])
            typeid.append(0)
            groups.append([base + 1 + i, base + 1 + n_anchors + i])
            typeid.append(1)
    return np.array(groups), np.array(typeid), ["Cbond", "Ligand"]


def members_of(typeid, types):
    """Return droplet_members for two_droplets' contiguous layout.

    typeid: per-particle type indices from two_droplets.
    types: its type names.
    """
    n_anchors = (len(typeid) // 2 - 1) // 2
    groups, btypeid, btypes = contiguous_bonds(n_anchors)
    return droplet_members(len(typeid), typeid, types, groups, btypeid, btypes,
                           body=None)


def rigid_pair(first, second, n_anchors=6, n_tethers=2):
    """Return two rigid-core droplets laid out the way a rigid system is stored.

    Each droplet's core and free particles come in molecule order, and every droplet's
    rigid constituents come after all of them, so a droplet is not one contiguous block.
    Anchors bond to the tether beads, binders to the anchors, and one dynamic RXNAB bond
    joins a binder of each droplet.

    Returns (positions, typeid, types, bond_groups, bond_typeid, bond_types, body).

    first, second: the droplet centres.
    n_anchors: anchors per droplet, each carrying one binder.
    n_tethers: coincident tether beads in each core.
    """
    types = ["centerC", "anchor", "patchA", "tether"]
    bond_types = ["Tether", "RXNAB", "Ligand"]
    angles = np.linspace(0.0, 2.0 * np.pi, n_anchors, endpoint=False)
    ring = np.stack([np.cos(angles), np.sin(angles), np.zeros_like(angles)], axis=1)
    positions, typeid, body, groups, btypeid = [], [], [], [], []
    cores, anchors, binders = [], [], []
    for center in (first, second):
        center = np.asarray(center, dtype=float)
        cores.append(len(positions))
        positions.append(center)
        typeid.append(0)
        body.append(cores[-1])
        anchors.append(list(range(len(positions), len(positions) + n_anchors)))
        positions.extend(center + RADIUS * ring)
        typeid += [1] * n_anchors
        body += [-1] * n_anchors
        binders.append(list(range(len(positions), len(positions) + n_anchors)))
        positions.extend(center + SHELL * ring)
        typeid += [2] * n_anchors
        body += [-1] * n_anchors
    for core, mine, theirs in zip(cores, anchors, binders):
        tethers = list(range(len(positions), len(positions) + n_tethers))
        positions.extend([positions[core]] * n_tethers)
        typeid += [3] * n_tethers
        body += [core] * n_tethers
        for i, (anchor, binder) in enumerate(zip(mine, theirs)):
            groups.append([tethers[i % n_tethers], anchor])
            btypeid.append(0)
            groups.append([anchor, binder])
            btypeid.append(2)
    groups.append([binders[0][0], binders[1][0]])
    btypeid.append(1)
    return (np.vstack(positions), np.array(typeid), types, np.array(groups),
            np.array(btypeid), bond_types, np.array(body))


class DropletMembersTest(unittest.TestCase):
    """Which particles belong to which droplet, however the frame stores them."""

    def test_contiguous_molecules_split_at_their_cores(self):
        _, typeid, types = two_droplets([0, 0, 0], [40, 0, 0])
        groups = members_of(typeid, types)
        self.assertEqual([g.tolist() for g in groups], [list(range(13)), list(range(13, 26))])

    def test_a_single_droplet_is_refused(self):
        _, typeid, types = two_droplets([0, 0, 0], [40, 0, 0])
        groups, btypeid, btypes = contiguous_bonds(6)
        first = groups[:12]
        with self.assertRaises(ValueError):
            droplet_members(13, typeid[:13], types, first, btypeid[:12], btypes)

    def test_constituents_stored_after_the_free_particles_join_their_own_droplet(self):
        """A rigid system stores every body's constituents after all free particles.

        A droplet is then not one contiguous block, and splitting the frame at the cores
        hands one droplet's tether beads to the other.
        """
        positions, typeid, types, bonds, btypeid, btypes, body = rigid_pair(
            [-20.0, 0.0, 0.0], [20.0, 5.0, 0.0])
        groups = droplet_members(len(typeid), typeid, types, bonds, btypeid, btypes, body)
        self.assertEqual(len(groups), 2)
        for group in groups:
            core = group[0]
            self.assertEqual(typeid[core], types.index("centerC"))
            tethers = group[typeid[group] == types.index("tether")]
            self.assertEqual(tethers.size, 2)
            np.testing.assert_allclose(positions[tethers], positions[[core, core]])
        self.assertEqual(sorted(np.concatenate(groups).tolist()), list(range(len(typeid))))

    def test_a_dynamic_bond_between_the_droplets_does_not_merge_them(self):
        positions, typeid, types, bonds, btypeid, btypes, body = rigid_pair(
            [-20.0, 0.0, 0.0], [20.0, 5.0, 0.0])
        groups = droplet_members(len(typeid), typeid, types, bonds, btypeid, btypes, body)
        rxnab = bonds[btypeid == btypes.index("RXNAB")][0]
        self.assertNotEqual(rxnab[0] in groups[0], rxnab[1] in groups[0])

    def test_a_particle_attached_to_no_core_is_refused(self):
        positions, typeid, types, bonds, btypeid, btypes, body = rigid_pair(
            [-20.0, 0.0, 0.0], [20.0, 5.0, 0.0])
        typeid = np.append(typeid, types.index("anchor"))
        body = np.append(body, -1)
        with self.assertRaises(ValueError):
            droplet_members(len(typeid), typeid, types, bonds, btypeid, btypes, body)

    def test_placing_moves_constituents_with_their_own_core(self):
        positions, typeid, types, bonds, btypeid, btypes, body = rigid_pair(
            [-20.0, 0.0, 0.0], [20.0, 5.0, 0.0])
        groups = droplet_members(len(typeid), typeid, types, bonds, btypeid, btypes, body)
        placed = place(positions, groups, [100.0, 100.0, 100.0], 30.0)
        for group in groups:
            tethers = group[typeid[group] == types.index("tether")]
            np.testing.assert_allclose(placed[tethers], placed[[group[0]] * tethers.size])
        centers = placed[[groups[0][0], groups[1][0]]]
        self.assertAlmostEqual(float(np.linalg.norm(centers[1] - centers[0])), 30.0)


class PlacementTest(unittest.TestCase):
    def setUp(self):
        self.box = [100.0, 100.0, 100.0]
        self.positions, typeid, types = two_droplets([-20.0, 0.0, 0.0], [20.0, 5.0, 0.0])
        self.groups = members_of(typeid, types)
        self.centers = np.array([self.positions[g[0]] for g in self.groups])

    def test_contact_separation_leaves_the_gap_between_shells(self):
        gap = 1.97
        separation = contact_separation(self.positions, self.groups, self.centers, gap)
        self.assertAlmostEqual(separation, 2 * SHELL + gap)

    def test_droplets_end_the_requested_distance_apart(self):
        placed = place(self.positions, self.groups, self.box, 25.0)
        centers = np.array([placed[g[0]] for g in self.groups])
        self.assertAlmostEqual(float(np.linalg.norm(centers[1] - centers[0])), 25.0)

    def test_the_midpoint_does_not_move(self):
        before = self.centers.mean(axis=0)
        placed = place(self.positions, self.groups, self.box, 25.0)
        after = np.array([placed[g[0]] for g in self.groups]).mean(axis=0)
        np.testing.assert_allclose(after, before, atol=1e-9)

    def test_each_droplet_moves_rigidly(self):
        """Only the droplets' positions change, never their internal geometry."""
        placed = place(self.positions, self.groups, self.box, 25.0)
        for g in self.groups:
            before = self.positions[g] - self.positions[g[0]]
            after = placed[g] - placed[g[0]]
            np.testing.assert_allclose(after, before, atol=1e-9)

    def test_closest_binder_pair_lands_at_the_bonding_distance(self):
        """Sparse or dense, the nearest pair must end up exactly at the target.

        Binders sit on a curved surface, so the pair nearest the contact axis is
        farther apart than the gap between the shells, by an amount that depends on
        how densely the surface is covered. Both cases must still reach the target,
        which is what puts the pair inside DyBond's rmin..rmax window.
        """
        target, rmin, rmax = 1.97, 1.5, 2.5
        for n_anchors in (6, 60):
            with self.subTest(n_anchors=n_anchors):
                positions, typeid, types = two_droplets(
                    [-20.0, 0.0, 0.0], [20.0, 5.0, 0.0], n_anchors)
                groups = members_of(typeid, types)
                binders = np.asarray(typeid) == types.index("patchA")
                placed, _, closest = place_at_bonding_distance(
                    positions, groups, binders, self.box, target)
                self.assertAlmostEqual(closest, target, places=5)
                measured = closest_binder_pair(placed, groups, binders, self.box)
                self.assertGreaterEqual(measured, rmin)
                self.assertLessEqual(measured, rmax)

    def test_the_cores_are_never_pushed_into_each_other(self):
        """Sparse binders must not be chased past the point where the cores repel.

        The nearest pair sits off the contact axis, so reaching the bonding distance can
        demand a separation inside the core-core cutoff; production would then start
        with the droplets overlapping and a large force pushing them apart.
        """
        target, minimum = 1.97, 26.0     # further apart than the target would put them
        positions, typeid, types = two_droplets(
            [-20.0, 0.0, 0.0], [20.0, 5.0, 0.0], n_anchors=6)
        groups = members_of(typeid, types)
        binders = np.asarray(typeid) == types.index("patchA")
        placed, separation, closest = place_at_bonding_distance(
            positions, groups, binders, self.box, target, minimum_separation=minimum)
        self.assertAlmostEqual(separation, minimum)
        self.assertGreater(closest, target, "held apart, so the pair stays farther off")

    def test_a_reachable_target_is_not_affected_by_the_limit(self):
        """The limit only bites when the target cannot be reached without overlap."""
        target = 1.97
        positions, typeid, types = two_droplets(
            [-20.0, 0.0, 0.0], [20.0, 5.0, 0.0], n_anchors=60)
        groups = members_of(typeid, types)
        binders = np.asarray(typeid) == types.index("patchA")
        _, _, closest = place_at_bonding_distance(
            positions, groups, binders, self.box, target, minimum_separation=1.0)
        self.assertAlmostEqual(closest, target, places=5)

    def test_every_particle_ends_inside_the_box(self):
        """HOOMD refuses a configuration with a particle outside the box.

        A droplet near an edge reaches past it, which is how a run died after the
        placement looked right: 4 of 1602 particles lay beyond the boundary.
        """
        positions, typeid, types = two_droplets(
            [-44.0, 0.0, 0.0], [44.0, 0.0, 0.0])
        groups = members_of(typeid, types)
        placed = place(positions, groups, self.box, 25.0)
        wrapped, images = wrap_into_box(placed, self.box)
        half = np.asarray(self.box) / 2.0
        self.assertTrue(np.all(np.abs(wrapped) <= half + 1e-9),
                        "every particle must lie inside the box")
        np.testing.assert_allclose(wrapped + images * np.asarray(self.box), placed,
                                   atol=1e-9)

    def test_droplets_are_placed_across_the_periodic_boundary(self):
        """Centres on opposite edges are nearest through the boundary, not across the box."""
        positions, typeid, types = two_droplets([-45.0, 0.0, 0.0], [45.0, 0.0, 0.0])
        groups = members_of(typeid, types)
        placed = place(positions, groups, self.box, 25.0)
        centers = np.array([placed[g[0]] for g in groups])
        separation = centers[1] - centers[0]
        separation -= np.asarray(self.box) * np.round(separation / np.asarray(self.box))
        self.assertAlmostEqual(float(np.linalg.norm(separation)), 25.0)


class OverlapTest(unittest.TestCase):
    """No cross-droplet pair may start inside the distance where its potential turns on.

    The core-core distance is not the binding constraint. A binder sits a ligand beyond
    its own core's surface, so as the droplets approach it enters the other droplet's
    core before the two cores meet. An expanded Lennard-Jones evaluated a fraction of
    sigma inside its turn-on distance is worth (sigma/r)^12: a tenth of sigma in is
    10^12 epsilon, which no integrator survives.
    """

    def setUp(self):
        self.box = [100.0, 100.0, 100.0]
        self.positions, self.typeid, self.types = two_droplets(
            [-20.0, 0.0, 0.0], [20.0, 5.0, 0.0], n_anchors=6)
        self.groups = members_of(self.typeid, self.types)
        self.binders = np.asarray(self.typeid) == self.types.index("patchA")

    def test_the_shells_bind_before_the_cores_do(self):
        """The safe separation exceeds the core-core contact the cores alone imply."""
        minimum = minimum_safe_separation(self.positions, self.groups, self.typeid,
                                          self.types, self.box, CONTACTS)
        self.assertGreater(minimum, CONTACTS[("centerC", "centerC")])

    def test_at_the_safe_separation_nothing_overlaps(self):
        minimum = minimum_safe_separation(self.positions, self.groups, self.typeid,
                                          self.types, self.box, CONTACTS)
        placed = place(self.positions, self.groups, self.box, minimum)
        margin = worst_margin(placed, self.groups, self.typeid, self.types,
                              self.box, CONTACTS)
        self.assertGreaterEqual(margin, -1e-6)

    def test_the_safe_separation_is_the_closest_that_is_safe(self):
        """Any tighter and something is overlapping: the bound is tight, not merely safe."""
        minimum = minimum_safe_separation(self.positions, self.groups, self.typeid,
                                          self.types, self.box, CONTACTS)
        closer = place(self.positions, self.groups, self.box, minimum - 0.05)
        self.assertLess(worst_margin(closer, self.groups, self.typeid, self.types,
                                     self.box, CONTACTS), 0.0)

    def test_chasing_the_bonding_distance_never_overlaps(self):
        """Sparse coverage puts the target out of reach; the limit must still hold."""
        minimum = minimum_safe_separation(self.positions, self.groups, self.typeid,
                                          self.types, self.box, CONTACTS)
        placed, separation, _ = place_at_bonding_distance(
            self.positions, self.groups, self.binders, self.box, 1.97,
            minimum_separation=minimum)
        self.assertAlmostEqual(separation, minimum)
        self.assertGreaterEqual(worst_margin(placed, self.groups, self.typeid,
                                             self.types, self.box, CONTACTS), -1e-6)

    def test_a_droplet_split_by_the_boundary_is_measured_whole(self):
        """The answer depends on the droplets, not on where the box edges fall.

        Trajectory frames wrap particles one by one, so a droplet near an edge arrives
        in pieces on opposite sides of the box.
        """
        box = [60.0, 60.0, 60.0]
        positions, typeid, types = two_droplets([-24.0, 0.0, 0.0], [12.0, 5.0, 0.0])
        groups = members_of(typeid, types)
        wrapped, _ = wrap_into_box(positions, box)
        self.assertFalse(np.allclose(wrapped, positions), "a droplet must actually be split")
        whole = minimum_safe_separation(positions, groups, typeid, types, box, CONTACTS)
        split = minimum_safe_separation(wrapped, groups, typeid, types, box, CONTACTS)
        self.assertAlmostEqual(split, whole, places=2)

    def test_a_box_too_small_for_the_pair_is_refused(self):
        """Past half the box, a droplet meets the other's periodic image first."""
        box = [40.0, 40.0, 40.0]
        positions, typeid, types = two_droplets([-8.0, 0.0, 0.0], [8.0, 0.0, 0.0])
        groups = members_of(typeid, types)
        with self.assertRaises(ValueError):
            minimum_safe_separation(positions, groups, typeid, types, box, CONTACTS)

    def test_a_pair_with_no_potential_does_not_constrain_the_placement(self):
        """Types absent from pairs.json, or given a zero cutoff, are not excluded volume."""
        inert = {key: value for key, value in CONTACTS.items() if "centerC" not in key}
        inert[("centerC", "centerC")] = 0.0
        minimum = minimum_safe_separation(self.positions, self.groups, self.typeid,
                                          self.types, self.box, inert)
        self.assertLess(minimum, CONTACTS[("centerC", "centerC")])


class ContactDistancesTest(unittest.TestCase):
    """The turn-on distances must be read as HOOMD applies them, from the shipped params."""

    def setUp(self):
        self.params = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   os.pardir, "params")

    def test_a_listed_cutoff_is_used_as_given(self):
        contacts = contact_distances(self.params)
        self.assertAlmostEqual(contacts[("centerC", "centerC")], 100.12246204830937)
        self.assertAlmostEqual(contacts[("anchor", "centerC")], 50.62246204830937)

    def test_an_unlisted_pair_turns_on_at_the_default_cutoff(self):
        contacts = contact_distances(self.params)
        self.assertAlmostEqual(contacts[("patchA", "patchB")], 2.0 ** (1.0 / 6.0))

    def test_every_interacting_type_pair_is_present(self):
        """A pair missing from the table would be free to overlap at placement."""
        contacts = contact_distances(self.params)
        types = ["anchor", "centerC", "patchA", "patchB"]
        expected = {tuple(sorted((a, b))) for a in types for b in types}
        self.assertEqual(set(contacts), expected)


class DefaultGapTest(unittest.TestCase):
    """The default gap is the rest length of the bond DyBond forms, from the shipped params."""

    def setUp(self):
        self.params = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   os.pardir, "params")

    def test_the_gap_is_the_rest_length_of_the_dynamic_bond(self):
        self.assertAlmostEqual(default_gap(self.params), 1.97)


if __name__ == "__main__":
    unittest.main()
