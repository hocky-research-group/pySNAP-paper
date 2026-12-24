import snap_workflow as workflow
import snap_simulate as simulate
import hoomd
import hoomd.write
import numpy as np


# A function without arguments can be passed to help save the current iteration
def save_data():
    return


with workflow.SPoint_Manager() as sm:
    # ---- Load parameters ----
    params = workflow.load_params()
    # pySNAP keeps each params/<stage>/ directory as a subtree of the parameter
    # tree. Overlay the overrides of the stages this one depends on and then of
    # this stage onto the base parameters, and drop the other stage subtrees, so
    # that for example params/prod/dybond.json becomes params["dybond"].
    MERGED_STAGES = ("equil", "prod")  # dependencies first, this stage last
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

    # ---- DyBond: derive koff from the swept epsilon where not given directly ----
    # New declarative schema: params["dybond"]["specs"][<type>] with kon/koff/etc.
    # build_simulation() constructs the DyBondUpdater automatically from this block.
    for name, spec in params["dybond"]["specs"].items():
        if spec.get("koff") is None and spec.get("epsilon") is not None:
            spec["koff"] = float(spec["kon"]) / np.exp(float(spec["epsilon"]))
        spec.pop("epsilon", None)  # build_dybond does not understand 'epsilon'
        print(f"[{name}] kon={spec['kon']} koff={spec['koff']}")

    # ---- DyBond temperature source: thermostat set kT or instantaneous kinetic T ----
    # build_dybond does not understand 'use_set_temperature'; it is applied to the
    # updater after the build.
    use_set_temperature = bool(params["dybond"].pop("use_set_temperature", False))

    # ---- Build the full simulation (auto-adds the dybond updater) ----
    # (TPS is logged declaratively via params/loggers.json -> params/writers.json 'performance')
    sim, hoomd_objs = simulate.hoomd.build_simulation(params)
    hoomd_objs["dybond"].use_set_temperature = use_set_temperature
    print(f"DyBond use_set_temperature={use_set_temperature}")

    # ---- Optional: log KE/PE/pressure to a text file ----
    thermo_name = params["dybond"]["thermo"]
    energy_compute = hoomd_objs["computes"][thermo_name]
    thermo_logger = hoomd.logging.Logger(categories=["scalar"])
    thermo_logger.add(
        energy_compute,
        quantities=["kinetic_energy", "potential_energy", "pressure"],
    )
    try:
        thermo_trigger = hoomd_objs["triggers"]["performance_period"]
    except KeyError:
        thermo_trigger = hoomd.trigger.Periodic(100000)
    thermo_table = hoomd.write.Table(
        thermo_trigger,
        thermo_logger,
        output=open("thermodynamic_log.txt", "a" if hoomd_objs["continue_file"] else "w",
                    buffering=1),
    )
    sim.operations.writers.append(thermo_table)

    # ---- Run production ----
    run_params = params["run_details"]
    # A stage submitted again after an interruption resumes from its own trajectory;
    # run only what is left of its length.
    steps = simulate.hoomd.remaining_steps(sim, int(run_params["steps"]),
                                           hoomd_objs["continue_file"])
    print(f"Running production (dynamic bonding) for {steps} steps...")
    sim.run(steps)

    print("Production completed successfully!")
    print(f"Final timestep: {sim.timestep}")
