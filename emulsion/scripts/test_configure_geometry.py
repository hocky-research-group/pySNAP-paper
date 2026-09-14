"""Tests for the geometry configuration of the emulsion example.

Run from the example directory with `python -m unittest discover scripts`; needs only
numpy, which generate_colloid_molecule.py already requires.

What matters physically is that every bond and pair offset matches the geometry the
molecule generator writes: anchors sit on the colloid surface, so a centre-to-anchor
bond spans the colloid radius, and a stale offset from another diameter puts the bond
far outside its range, where minimization ejects particles from the box.
"""

import json
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
EXAMPLE = SCRIPTS.parent

#: The shipped geometry, which the configured values must reproduce exactly.
SHIPPED = dict(diameter=100, mass=1000, gamma=1.0, cbond_rest=50.5, box_length=400)


def configure(params_dir, diameter, num_anchors, ligand_length=1.0):
    """Write the molecules and patch the params for one geometry, in params_dir.

    params_dir: a Path to a copy of the example's params/ tree.
    diameter: colloid diameter D.
    num_anchors: number of surface anchors N.
    ligand_length: distance from an anchor to its binder.
    """
    subprocess.run(
        [sys.executable, str(SCRIPTS / "generate_colloid_molecule.py"),
         "--diameter", str(diameter), "--num-anchors", str(num_anchors),
         "--ligand-length", str(ligand_length),
         "--output-dir", str(params_dir / "molecules")],
        check=True, capture_output=True,
    )
    subprocess.run(
        [sys.executable, str(SCRIPTS / "configure_geometry.py"),
         "--diameter", str(diameter), "--num-anchors", str(num_anchors),
         "--params-dir", str(params_dir)],
        check=True, capture_output=True,
    )


def read(params_dir, name):
    """Return one params file as a dict. name is its filename, e.g. "box.json"."""
    return json.loads((params_dir / name).read_text())


def cbond_spec(params_dir):
    """Return the bond-class parameters holding Cbond, from bonds.json."""
    for info in read(params_dir, "bonds.json")["specs"].values():
        if "Cbond" in info.get("params", {}):
            return info
    raise AssertionError("no bond class defines Cbond")


class ConfigureGeometryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.params = Path(self.tmp) / "params"
        shutil.copytree(EXAMPLE / "params", self.params)
        for stale in (self.params / "molecules").glob("*.json"):
            stale.unlink()
        self.addCleanup(shutil.rmtree, self.tmp)

    def test_shipped_geometry_is_reproduced(self):
        """D = 100 must come back to the values the example ships with."""
        configure(self.params, 100, 200)
        particles = read(self.params, "particles.json")
        center = particles["types"].index("centerC")
        self.assertEqual(particles["diameters"][center], SHIPPED["diameter"])
        self.assertEqual(particles["mass"][center], SHIPPED["mass"])
        self.assertEqual(cbond_spec(self.params)["params"]["Cbond"]["r0"],
                         SHIPPED["cbond_rest"])
        self.assertEqual(
            read(self.params, "integrator.json")["method"]["gamma"]["centerC"],
            SHIPPED["gamma"])
        self.assertEqual(read(self.params, "box.json")["box_length"],
                         SHIPPED["box_length"])

    def test_scalings_with_diameter(self):
        """Mass follows the colloid volume; drag, bond offset and box follow its size."""
        for diameter, anchors, mass, rest, box in [
            (50, 100, 125.0, 25.5, 200.0),
            (200, 800, 8000.0, 100.5, 800.0),
        ]:
            with self.subTest(diameter=diameter):
                self.setUp()
                configure(self.params, diameter, anchors)
                particles = read(self.params, "particles.json")
                center = particles["types"].index("centerC")
                self.assertEqual(particles["diameters"][center], diameter)
                self.assertAlmostEqual(particles["mass"][center], mass)
                self.assertAlmostEqual(
                    read(self.params, "integrator.json")["method"]["gamma"]["centerC"],
                    diameter / 100.0)
                self.assertAlmostEqual(
                    cbond_spec(self.params)["params"]["Cbond"]["r0"], rest)
                self.assertAlmostEqual(read(self.params, "box.json")["box_length"], box)

    def test_every_bond_sits_at_its_rest_length(self):
        """The generated geometry must match what the bond parameters expect.

        These are harmonic bonds, so nothing diverges; what matters is that a bond is
        not born stretched. A rest length left over from another diameter shows up here
        as a bond tens of sigma from where it should be.
        """
        import numpy as np

        for diameter, anchors in [(50, 100), (100, 200), (200, 800)]:
            with self.subTest(diameter=diameter):
                self.setUp()
                configure(self.params, diameter, anchors)
                spec = cbond_spec(self.params)
                molecule = read(self.params / "molecules",
                                f"{diameter}C{anchors}A.json")
                positions = np.asarray(molecule["particle_positions"], dtype=float)
                bond_types = read(self.params, "bonds.json")["types"]
                for (i, j), type_id in zip(molecule["bond_groups"],
                                           molecule["bond_typeid"]):
                    name = bond_types[type_id]
                    params = spec["params"].get(name, spec["default_params"])
                    length = float(np.linalg.norm(positions[i] - positions[j]))
                    # Places 3: the Fibonacci placement scatters by ~1e-5, while a
                    # rest length from another diameter is out by tens of sigma.
                    self.assertAlmostEqual(length, params["r0"], places=3, msg=name)

    def test_configuring_twice_changes_nothing(self):
        """The script is run once per experiment folder, but must be safe to repeat."""
        configure(self.params, 50, 100)
        once = {name: (self.params / name).read_text()
                for name in ("particles.json", "pairs.json", "bonds.json", "box.json",
                             "integrator.json")}
        configure(self.params, 50, 100)
        for name, text in once.items():
            self.assertEqual((self.params / name).read_text(), text, name)

    def test_starting_box_holds_the_colloids(self):
        """The initial box must fit two colloids and exceed the compressed target."""
        for diameter, anchors, eta in [(50, 100, 0.08), (200, 800, 0.08)]:
            with self.subTest(diameter=diameter):
                self.setUp()
                configure(self.params, diameter, anchors)
                box_length = read(self.params, "box.json")["box_length"]
                self.assertGreater(box_length, 2 * diameter)
                target = (2 * math.pi / 6 * diameter ** 3 / eta) ** (1 / 3)
                self.assertGreater(box_length, target)


if __name__ == "__main__":
    unittest.main()
