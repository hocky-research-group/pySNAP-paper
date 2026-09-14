import snap_workflow as workflow
import snap_simulate as simulate
import hoomd
import numpy as np
import os

# ---- Load parameters ----
params = workflow.load_params()
# pySNAP keeps each params/<stage>/ directory as a subtree of the parameter
# tree. Overlay the overrides of the stages this one depends on and then of
# this stage onto the base parameters, and drop the other stage subtrees, so
# that for example params/prod/dybond.json becomes params["dybond"].
MERGED_STAGES = ("equil",)  # dependencies first, this stage last
for stage in ("equil", "prod"):
    overrides = params.params.pop(stage, {})
    if stage not in MERGED_STAGES:
        continue
    for key, value in overrides.items():
        if key in params.params:
            params.params[key].update(value)
        else:
            params.params[key] = value
params.update()
for mol in params.params.get("molecules", {}).values():
    if "num_molecules" in mol:
        mol["num_molecules"] = int(mol["num_molecules"])


# A function without arguments can be passed to help save the current iteration
def save_data():
    return


job_vars = workflow.load_job()

with workflow.SPoint_Manager() as sm:
    # ---- Generate initial system configuration ----
    print("Generating initial system configuration...")
    simulate.system.gen_mixture(params, "init.gsd")
    if not os.path.exists("init.gsd"):
        raise RuntimeError("init.gsd was not created after gen_mixture")
    print(f"init.gsd created ({os.path.getsize('init.gsd')} bytes)")

    # ---- Build complete HOOMD simulation ----
    print("Building HOOMD simulation (integrator, forces, writers)...")
    sim, hoomd_objs = simulate.hoomd.build_simulation(params)

    # nc=0 has no NC molecules -> no NCangle angles. Drop the angle force so HOOMD
    # does not raise "No angle types in system" when the integrator attaches.
    if len(sim.state.angle_types) == 0:
        from hoomd.md.angle import Angle
        removed = [f for f in sim.operations.integrator.forces if isinstance(f, Angle)]
        for f in removed:
            sim.operations.integrator.forces.remove(f)
        print(f"No angle types in state -> removed {len(removed)} angle force(s)")

    # ---- Performance / TPS log (prints to stdout -> spoint.log) ----
    perf_logger = hoomd.logging.Logger(categories=["scalar"])
    perf_logger.add(sim, quantities=["timestep", "tps", "walltime"])
    try:
        perf_trigger = hoomd_objs["triggers"]["performance_period"]
    except KeyError:
        perf_trigger = hoomd.trigger.Periodic(100000)
    sim.operations.writers.append(
        hoomd.write.Table(trigger=perf_trigger, logger=perf_logger)
    )

    # ---- FIRE minimization ----
    print("Starting FIRE minimization...")
    saved_integrator = sim.operations.integrator
    fire = hoomd.md.minimize.FIRE(dt=0.001,
                                  force_tol=1e-2,
                                  angmom_tol=1e-2,
                                  energy_tol=1e-7)
    fire.methods.append(hoomd.md.methods.ConstantVolume(filter=hoomd.filter.All()))
    fire.forces = saved_integrator.forces
    sim.operations.integrator = fire
    while not fire.converged:
        sim.run(100)
    print("Minimization finished.")

    # Switch back to the original (Langevin) integrator and re-thermalize
    sim.operations.integrator = saved_integrator
    sim.state.thermalize_particle_momenta(filter=hoomd.filter.All(), kT=1.0)

    # ---- Box resize (compress to target packing fraction) ----
    box_resize = None
    if "box_resize" in params.params:
        print("Applying box resize during equilibration...")
        box_resize_params = params.params["box_resize"]
        current_box = sim.state.box
        print(f"Initial box: Lx={current_box.Lx}, Ly={current_box.Ly}, Lz={current_box.Lz}")

        eta = float(box_resize_params["eta"])
        print(f"Target packing fraction eta: {eta}")

        temp_box_params = params.params["box"].copy()
        temp_box_params.pop("box_length", None)
        temp_box_params["vol_frac"] = eta
        if not temp_box_params.get("vol_frac_mols"):
            temp_box_params["vol_frac_mols"] = list(params.params["molecules"].keys())

        target_box_length = simulate.system.calc_box_length(
            temp_box_params,
            params.params["molecules"],
            params.params["particles"],
        )
        print(f"Target box length: {target_box_length}")
        final_box = hoomd.Box(*target_box_length)

        t_ramp = int(box_resize_params["t_ramp"])
        resize_trigger = hoomd_objs["triggers"][box_resize_params["trigger"]]
        ramp = hoomd.variant.Ramp(A=0, B=1, t_start=sim.timestep, t_ramp=t_ramp)

        try:
            box_variant = hoomd.variant.box.Interpolate(
                initial_box=current_box, final_box=final_box, variant=ramp
            )
            box_resize = hoomd.update.BoxResize(trigger=resize_trigger, box=box_variant)
        except Exception:
            box_resize = hoomd.update.BoxResize(
                trigger=resize_trigger, box1=current_box, box2=final_box, variant=ramp
            )
        sim.operations.updaters.append(box_resize)
        print(f"Box resize updater added with a {t_ramp}-step ramp")

    # ---- Run equilibration ----
    run_params = params.params["run_details"]
    steps = int(run_params["steps"])
    print(f"Running equilibration for {steps} steps...")
    sim.run(steps)

    if box_resize is not None:
        sim.operations.updaters.remove(box_resize)
        fb = sim.state.box
        print(f"Final box after resize: Lx={fb.Lx}, Ly={fb.Ly}, Lz={fb.Lz}")

    print("Equilibration completed successfully!")
    print(f"Final timestep: {sim.timestep}")
