# Late carbon reductions do not rescue the AMOC near its edge state

Masoud Rostami, Bijan Fallah and Li-Yun Fu.

Code and model outputs for the conceptual model in the paper. The Julia environment is pinned in Project.toml and Manifest.toml (Julia 1.11). Run the scripts from this folder with

    julia --project=. scripts/<name>.jl

and keep the runs to four threads with JULIA_NUM_THREADS=4.

## Folders

src holds the model definitions and estimators. scripts holds the runs that produce each result and the analysis that reads them. test checks the code on exactly solvable systems. results holds the decision rules and the small result files. legacy_reproduction holds the scripts that reproduce the foundation model in its original Julia 1.8.5 environment.

## Inputs

Large model outputs and edge tracks stay outside the repository. The scripts read them from a data folder passed as an argument. The legacy_reproduction scripts set EDGETRACK_SRC to the src folder of the foundation repository amoc-edgetrack by Oliver Mehling (MIT licence, text in LICENSE-THIRD-PARTY-amoc-edgetrack.txt).

## Licence

MIT. See LICENSE.
