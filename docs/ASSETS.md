# Optional release attachments

Verify the downloaded files against RELEASE_SHA256SUMS. Paths below assume the assets are one directory above the repository in release_assets/.

    python src/native.py ../release_assets/openfast_outputs.zip
    python src/archive.py ../release_assets/trajectories.zip --replay first

The native script reads 16 uncompressed OpenFAST FileID 3 output streams from the ZIP and validates the input channels, native scoring histories and auxiliary model histories. The archive script re-scores 110 returned reference cases and 228 unique 20 Hz offset trajectories. Use --replay all to refit all 230 offset Stage-II configurations from their saved inputs, including the two lower rates. A specific experiment_id also works.

The trajectories archive has reference folders keyed by dataset and noise/seed, offset folders keyed by experiment_id, and WBI predictions and histories. The five-mass reference trajectories can be generated with the main runner. The output files, parameter snapshots and timestamps establish the numerical replay boundary.

The optional input snapshot openfast_inputs_review.zip contains model files, a setup note, deterministic winds, stochastic input settings and D80/D90 change records. The unused TurbSim coherent-event path was made relative. Original stochastic fields are supplied separately in wind_fields.zip. Use the case-specific inflow paths. Running the upstream simulator requires OpenFAST 3.4.1 and a compatible external controller. The assembled decks have not been independently rerun. Respect upstream terms before redistributing any of these materials.
