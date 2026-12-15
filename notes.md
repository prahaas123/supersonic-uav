# Notes

## Engine data

- assuming the RDE from <https://doi.org/10.1007/s00193-024-01185-2>
- airbreathing-RDE using Jet-A1 as fuel
- OD: 141mm, ID: 110mm, chamber length: 125/276mm
- 1014g/s air flow with 86.2g/s A1 flow (1.25 equivalence ratio) -> thrust of 1375N
- scaling down -> 263.5g/s air with 21.6 g/s A1 fuel -> thrust of 343.75N
- T/W range (just engine components) of 5-12 (source: JP Hickey) -> giving engine weight of 2.92kg to 7kg

## Supersonic case setup

- case template done & validated using baseline design
- core independance done (50 cores per job)
- post processing script done
- grid independance done (level 4 chosen)

### Case Template Details

- solver: rhoCentralFoam (density-based, Kurganov flux), to 0.02 s at maxCo 0.5; k-omega SST
- mesh: snappyHexMesh half domain (~1.23M cells), 5 prism layers (0.8 mm first layer, ratio 1.2)
- BCs:
  - fixed p/T + freestream velocity at the inlet
  - freestreamPressure far field
  - zeroGradient outlet
  - no-slip wall with wall functions
- schemes: vanLeer reconstruction, cellMDLimited gradients, upwind for k/omega

## Parametric UAV model in OpenVSP

- parametric model generated and tied to case evaluations directly
- mach cone at mach 1.5 is about 48.2° -> sweep angle of 50° or higher
- fuselage: von Karman nose, 140 mm diameter cylinder, flat 100 mm exhaust 180 mm behind wing root trailing edge

## Design space exploration

- using latin hypercube sampling - 512 samples
- total of 14 parameters in sampling

## Surrogate modelling

- seperate models for lift, drag and pitching moment
- using the gaussian process method
- using 5-fold method for validation

## Weight estimation

- MTOW = engine weight + structural weight + payload weight + fuel weight = 20kg
- assuming: structure + systems weight (without engine) is 5.62kg (3.37kg structure: 2.22kg airframe from the structural model + 0.70kg inlet/S-duct + 0.45kg engine mounts; 2.25kg systems): -> leaves 10.0 kg for payload + fuel
- chosen fuel weight: 7kg (3kg left for payload) -> approx. range of 365km and endurance of 15 minutes, including the climb from launch to mach 1.5 at 15km (2.17kg fuel, 109s, 17km)
- 7kg of jet A1 fuel -> 8.75L required fuel tank volume

## Constraint analysis data

- fixed T/W of 1.75 from thrust = 35.04kg and weight = 20kg
- refer to constraint analysis image for chosen constraints (various sources for constraint equations)
- allowable wing loading: 50 N/m^2 to 3500 N/m^2 -> gives allowable wing area: 0.056 m^2 to 3.92 m^2

## CFD optimization loop

- optimization loop was run 7 times, till R^2 of 98.5% for lift, drag and pitching moment surrogates
- design 543 chosen -> least drag while still meeting constraints

## Inlet optimization loop

- parametric modelling of inlet geometry created in python
- validated of inlet openfoam template with baseline case
- create and run DSE script for inlet design
  - design 39 chosen because: highest pressure recovery with a mass flow ratio of above 95% (will minimize drag from spillage at the inlet), no seperation, and one of the smallest wetted area

## Detail Design

- Vertical tail sizing: x
- The rear part of the inlet fairing was limited to a slope of 11° to prevent flow seperation
- Fuselage was modified:
  - Von-karman shaped nose to minimize drag
  - Area rule used to modify fuselage cross sections to minimize wave drag
- Diverter added below inlet to prevent unwanted pressure buildup

## Detail Aerodynamic Analysis

- full model designed in Solidworks
- flight envelope
  - climb from mach 0.1 at 0km altitude to mach 0.9 at 11km altitude
  - accelerate to mach 1.2 at 11km altitude
  - climb to mach 1.5 at 15km altitude
- validated supersonic template
- validated subsonic template
- get results for full flight envelope

### Detail Subsonic Case Template

- solver: steady rhoSimpleFoam, k-omega SST, ideal gas with constant cp and Sutherland viscosity
- mesh: snappyHexMesh half model, 5 prism layers on the airframe
- BCs:
  - fixed p_inf and freestream velocity at the far field (including outlet)
  - engine back pressure at the duct outlet (1D, from recovery, ramped over 500 iterations)
  - exhaust at the design mass flow and T0 = 2250 K
  - adiabatic no-slip walls with Spalding wall functions
- schemes: first order for 500 iterations, then second order (limitedLinear)

### Detail Supersonic Case Template

- solver: rhoCentralFoam with local time stepping (max Courant 0.4), k-omega SST, ideal gas with constant cp and Sutherland viscosity
- mesh: snappyHexMesh half model, 5 prism layers on the airframe
- geometry: the duct continues past the engine face into an engine extension that contracts to a choked throat and diverges to the outlet
- BCs:
  - supersonic free stream on the far field (fixed at inflow faces, extrapolated at outflow faces)
  - engine as a choked plug: the throat stands in for the RDE's choked injectors and sets the engine's demand
  - outlet pressure behind the throat at 20% of the estimated engine-face p0, ramped down over 1500 iterations, with the duct started at rest
  - exhaust: mass-flow inlet (engine-face air flow + fuel) at T0 = 2250 K
  - adiabatic no-slip walls with Spalding wall functions
- schemes: vanLeer reconstruction, cellMDLimited gradients, limitedLinear for k/omega

## Stability Analysis

- evaluate stability derivatives, static margin and CG envelopes, & trim conditions
- finalize component placement to satisfy CG envelope - TODO
  - fuel tanks, engine, inlet location, etc
