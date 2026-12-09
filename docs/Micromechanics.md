---
layout: default
title: Micromechanics Implementation
parent: Mechanics Module
nav_order: 1
description: "Guide to the sub-cellular element implementation of the mechanics module: model, API, configuration and kernels"
---

# Micromechanics Implementation
{: .no_toc }

Micromechanics is PhysiCore's sub-cellular element implementation of the mechanics module. A cell is not one particle but a cluster of elements held together by a short-range potential, so cells have a shape, deform against each other, and can grow and divide: elements swell as the cell gains volume, split in two when they have doubled, and a cell divides by splitting its elements between two cells.

## Table of Contents
{: .no_toc .text-delta }

1. TOC
{:toc}

---

## Model

The model follows Sandersius and Newman, *Phys. Biol.* **5** (2008) 015002.

### Equation of Motion

Every element $i$ moves without inertia:

$$
\eta_i\,\dot{\mathbf{x}}_i = \sum_{j} \mathbf{F}_{ij} + \mathbf{F}_i^{\text{wall}} + \eta_i\,v_c\,\mathbf{d}_c + \boldsymbol{\xi}_i
$$

- $\eta_i = s_i\,\eta$ is the drag of element $i$. $\eta$ is set by the type of its cell, and $s_i$ is the size of the element: 1, unless its cell has grown (see [Growth by Volume](#growth-by-volume)).
- $\mathbf{F}_{ij}$ is the force from element $j$, from the pair potential below.
- $\mathbf{F}_i^{\text{wall}}$ is the force of the walls of the domain, if they are switched on.
- $v_c\,\mathbf{d}_c$ is the migration velocity of the element's cell, if the cell is motile.
- $\boldsymbol{\xi}_i$ is thermal noise with $\langle \xi\,\xi \rangle = 2\,kT\,\eta_i$, if the thermal energy $kT$ is not zero, so an element diffuses with $D = kT/\eta_i$.

Positions are advanced with the forward Euler scheme (Euler-Maruyama with noise).

### Pair Potential

$$
V(r) = u\left(t^2 - 2t\right), \qquad t = \exp\!\left[\rho\left(1 - \frac{r^2}{r_\text{eq}^2}\right)\right]
$$

The minimum $-u$ is at the equilibrium distance $r_\text{eq}$; the stiffness there is $8\rho^2 u / r_\text{eq}^2$. Interactions are cut off at `cutoff_factor` equilibrium distances.

### Three Kinds of Pairs

| Two elements of | Equilibrium distance | Well depth | Attraction multiplied by |
|---|---|---|---|
| the same cell, of type $t$ | $r_t$ | $u_t$ | 1 |
| two cells of the same type $t$ | $r_t$ | $c_t$ | $a_{tt}$ |
| two cells of the types $t$ and $s$ | $(r_t + r_s)/2$ | $\sqrt{c_t c_s}$ | $\sqrt{a_{ts} a_{st}}$ |

The well inside a cell ($u_t$) is deeper than the well between cells ($c_t$), which keeps a cell together. An adhesion affinity $a$, between 0 and 1, weakens only the attractive side of the potential: cells with the affinity 0 do not stick but still cannot overlap. The geometric means are those of PhysiCell.

The table holds for elements of size 1. Larger elements interact as described in [Growth by Volume](#growth-by-volume).

### Growth by Volume

A cell grows by gaining volume, not by adding elements at its surface. Its elements swell, and an element that has doubled splits in two. What stays the same while a cell grows is its *material*: the stiffness per length and the drag per volume are constants of the cell type, while the totals of the cell grow with its volume.

**Size.** Every element has the volume $s\,v_0$. $v_0$ is the volume one element takes in a close packing at the equilibrium distance: $r_\text{eq}^3/\sqrt2$ in three dimensions, $\tfrac{\sqrt3}{2}r_\text{eq}^2$ in two and $r_\text{eq}$ in one. The size $s = 1 + k/m$ is stored as a whole number $k$ of increments $v_0/m$, so it is exact and does not drift. $m$ is the growth granularity, 16 by default.

**Scaling.** In $d$ dimensions an element of size $s$ has

| Quantity | Element of size $s$ | Why |
|---|---|---|
| equilibrium distance | $s^{1/d}\,r_\text{eq}$ | its linear size |
| drag | $s\,\eta$ | the drag per volume is a property of the material |
| well depths | $s\,u$ and $s\,c$ | the elastic modulus is a property of the material, see below |
| bond stiffness $8\rho^2 u/r_\text{eq}^2$ | $s^{1-2/d}$ times that of size 1 | follows from the two above |

Steepness $\rho$ and cutoff factor describe the shape of the potential and do not change.

Why the well depth goes as $s$: stretch a block of elements of size $s$ uniformly by a strain $\varepsilon$. Each bond stores $\tfrac12\,\kappa\,(\varepsilon r_\text{eq})^2 = 4\rho^2 u\,\varepsilon^2$, independent of its length, and a unit volume holds a number of bonds proportional to $1/s$. The energy per volume, and so the modulus, is therefore proportional to $u/s$, and stays that of the cell type only if $u \propto s$. This is equation 5 of Sandersius and Newman, $u = \kappa\,r_\text{eq}^2/(8\rho^2)$, with $\kappa \propto s^{1/3}$ and $r_\text{eq}^2 \propto s^{2/3}$ in three dimensions.

**Pairs of unequal size.** Two elements $i$ and $j$ interact with the equilibrium distance $(r_i + r_j)/2$, the contact of two spheres, where $r_i = s_i^{1/d}\,r_t$ for an element of a cell of type $t$. The well depth of the pair from the table above is multiplied by $\sqrt{s_i s_j}$, and the cutoff is `cutoff_factor` times the equilibrium distance of the pair. The neighbour grid is widened by the largest $s^{1/d}$ there is, so no pair is missed.

**Handing out volume.** `grow_cell(cell, volume)` takes a volume in units of $v_0$ and turns it into $\text{volume}\cdot m$ increments, each given to an element of the cell chosen at random. A remainder below one increment waits for the next call. The random choices come from the seed and the number of increments handed out so far, so results do not depend on the number of threads, and `grow_cell(c, 0.5)` twice equals `grow_cell(c, 1.0)` once. A cell without elements gets its first one, of size 1, at its position once it has been given $v_0$. How fast a cell grows is the caller's choice: a growth rate is applied by passing rate × timestep at every step.

**The split.** An element that reaches $s = 2$ becomes two elements of size 1. Volume and drag are conserved ($2 \cdot \eta = 2\eta$). Placing the two at their final distance at once would be violent: they span $2\,r_\text{eq}$ along their axis, the parent only $2^{1/d}\,r_\text{eq}$, so they would push $(2 - 2^{1/d})/2 \approx 0.37\,r_\text{eq}$ (in 3D) into the neighbours on that axis. At a high steepness one Euler step then throws elements out of the cell. The split is therefore gradual:

- **Axis.** Of 64 random directions, the one on which the more crowded daughter has the most room at the final distance. Room is the distance to the nearest other element over the equilibrium distance of that pair.
- **Start.** The daughters start at $\mathbf{x} \pm \tfrac12 p_0\,r_\text{eq}\,\mathbf{d}$, with $p_0 = 2^{1/d} - 1$: 0.26 in 3D and 0.41 in 2D. Both lie inside the parent, and the centre of mass does not move. In 1D $p_0 = 1$: two daughters of length $r_\text{eq}$ fill their parent exactly, and there is nothing to ramp.
- **Ramp.** For a time $\tau$ the bond between the two daughters has the equilibrium distance $p\,r_\text{eq}$ and the well depth $p^2 u$, with $p$ rising linearly from $p_0$ to 1. The stiffness $8\rho^2 (p^2 u)/(p\,r_\text{eq})^2$ does not depend on $p$, so the ramp does not lower the stable timestep. The daughters push apart like a growing rod and move their neighbours aside at that pace. $\tau$ is `split_duration` relaxation times $\eta/\kappa$ of the type, with $\kappa = 8\rho^2 u/r_\text{eq}^2$; 5 by default, and 0 places the daughters at their final distance at once.
- **No split during a ramp.** A daughter still in its ramp and one increment short of splitting waits: the increments drawn for it go to the other elements of its cell. If all of them wait, the volume stays pending until a ramp ends. Ending a ramp early would put the pair at its full equilibrium distance while it is still much closer.
- **Division.** If `divide_cell` puts two ramping daughters into different cells, the ramp continues with the well between the two cells.

**The cell.** Everything that sums over the elements of a cell weighs them by size:

- the position and velocity of a cell are those of its centre of mass, $\mathbf{X}_c = \sum_i s_i \mathbf{x}_i / \sum_i s_i$, and `longest_axis` uses the covariance weighted the same way;
- the volume is $V_c = v_0 \sum_i s_i$ (`cell_interface::volume()`), which is also the volume used for the pressure;
- `divide_cell` cuts so that the daughter holds the requested fraction of the volume.

With all sizes 1 and no growth this is the model without sizes, bit for bit.

**What it gives.** A ball of 64 elements that doubles its volume stays a compact ball: its radius of gyration grows by 1.25 at $\rho = 2$ and by 1.27 at $\rho = 4$, as much as that of a relaxed ball of 128 elements (1.25 and 1.27; $2^{1/3} = 1.26$ for a continuum). No element leaves its cell, alone or among six neighbouring cells, and without noise no step moves an element by more than $0.03\,r_\text{eq}$. With thermal noise ($kT = 0.05\,u$, $\rho = 4$) the cell still doubles compactly (1.28). The earlier rule, which added a whole element next to a random member, gave lumpy cells at $\rho = 4$ (1.40) that lost elements. *(solver tests `test_growth_by_volume.cpp`)*

Not covered: shrinking and death, which would need elements to merge, and the growth law itself, which belongs to the phenotype.

### What Else the Model Has

| Feature | In short |
|---|---|
| Scaling | `scale_to_elements` turns the radius, stiffness and damping of a cell into element values for any number of elements (three dimensions) |
| Growth | `grow_cell` adds volume to a cell; its elements swell and split when they have doubled |
| Division | `divide_cell` splits the elements of a cell by a plane, at any ratio |
| Motility | a persistent random walk of the cell: speed, persistence time, bias |
| Pressure | the virial of the forces from outside a cell, positive under compression |
| Walls | a soft repulsion at the faces of the domain, with a hard stop behind it |
| Reproducibility | all random numbers follow from one seed; results do not depend on the number of threads |

Every parameter, with hints on choosing it, is explained in `mechanics/micromechanics/docs/Parameters.md`. Each feature has a notebook in `mechanics/micromechanics/docs/notebooks/`.

## Structure

**Namespace:** `physicore::mechanics::micromechanics`

**Location:** `mechanics/micromechanics/`

The module follows the layout of BioFVM:

| Part | Where | What |
|---|---|---|
| Public API | `include/micromechanics/` | `environment`, `environment_builder`, `cell_type`, `simulation_parameters`, the cell and sub-agent interfaces, `solver`, `solver_registry`, `serializer` |
| Library | `src/` | data, containers, settings reader, VTK output |
| Kernel | `kernels/openmp_solver/` | the solver backend, registered as `"openmp_solver"` |
| Examples | `examples/` | small programs that print CSV or VTK |
| Documentation | `docs/` | parameter reference and notebooks |

### Data

Cells and their elements ("sub-agents") live in two containers of the shared `generic_agent_and_data_container`, each a structure of arrays:

- **Sub-agents** (`environment::agents`): position, velocity, the index of their cell, their size (as a number of growth increments) and, for a while after a split, the other daughter and the time left of their ramp.
- **Cells** (`environment::cells`): type, motility, the volume given by `grow_cell` that is not yet handed out, and what the solver derives from the sub-agents (position, velocity, number of sub-agents, volume, pressure).

A sub-agent refers to its cell by the cell's index. Containers remove an item by moving the last one into its place, so cells and sub-agents must be created and removed through `environment`, which keeps those indices valid.

### Solver

A backend implements `solver`:

```cpp
class solver
{
public:
	virtual void initialize(environment& e) = 0;
	virtual void solve(environment& e, index_t iterations) = 0;
};
```

`environment` is a `timestep_executor`: `run_single_timestep()` calls `solver->solve(*this, 1)`.

The OpenMP kernel does, in every iteration:

1. choose the motility direction of every motile cell;
2. sort the sub-agents into a uniform grid and compute the pair forces and the wall forces;
3. advance the positions, add the noise, put back any sub-agent that left a walled domain, and count down the ramps of recent splits.

After the last iteration it updates the cells: position, velocity, number of sub-agents, volume and pressure.

## Using It

### From a Settings File

A simulation can be described by the PhysiCell settings file. Fields PhysiCell already has are reused (domain, `dt_mechanics`, the virtual wall option, the volume, adhesion affinities and motility of each cell definition, the file of cell positions). Each cell definition gets one new block, `<sub_cellular_elements>`.

```cpp
#include <micromechanics/environment.h>

using namespace physicore::mechanics::micromechanics;

auto env = environment::create_from_config("settings.xml");

for (int step = 0; step < 1000; ++step)
{
	env->run_single_timestep();
}
```

`mechanics/micromechanics/examples/settings.xml` is a complete small file with two cell types.

### In Code

```cpp
#include <array>

#include <micromechanics/cell_parameters.h>
#include <micromechanics/environment_builder.h>

using namespace physicore;
using namespace physicore::mechanics::micromechanics;

// a cell of radius 10 made of 64 elements, from its stiffness and damping
const cell_parameters cell { .radius = 10.0, .stiffness = 5000.0, .damping = 5000.0 };
cell_type epithelial = scale_to_elements(cell, 64);
epithelial.name = "epithelial";

environment_builder builder;
builder.resize(3, { -100, -100, -100 }, { 100, 100, 100 }, { 20, 20, 20 });
builder.set_time_step(0.002);
builder.set_domain_walls(true);
const index_t type = builder.add_cell_type(epithelial);

auto env = builder.build();

const std::array<real_t, 3> centre = { 0.0, 0.0, 0.0 };
env->create_cell_of_type(type, centre);

env->solver->solve(*env, 500);
```

`build()` refuses values that cannot work, among them a timestep beyond the stability limit of forward Euler; `largest_stable_timestep` returns that limit for a cell type.

### Several Cell Types

```cpp
cell_type first;
first.name = "first";
first.elements_per_cell = 19;
first.adhesion_affinities = { 1.0, 0.1 }; // to itself, to the second type

cell_type second = first;
second.name = "second";
second.adhesion_affinities = { 0.1, 1.0 };

builder.add_cell_type(first);
builder.add_cell_type(second);
```

### Growth and Division

```cpp
// one element volume v0 more for the first cell (grow_cell(0) is the same);
// a growth rate is applied by passing rate * timestep at every step
env->grow_cell(0, 1.0);

// divide it across its longest axis; the daughter gets 30% of the volume
const auto axis = env->longest_axis(0);
cell_interface* daughter = env->divide_cell(0, axis, 0.3);
```

These are operations: when a cell grows or divides is decided by the code that drives the simulation.

### Reading the State

```cpp
for (index_t c = 0; c < env->cells->size(); ++c)
{
	cell_interface* a_cell = env->cells->get_agent_at(c);
	const auto position = a_cell->position(); // centre of its sub-agents
	const real_t pressure = a_cell->pressure();
	const index_t elements = a_cell->agent_count();
}

for (index_t i = 0; i < env->agents->size(); ++i)
{
	agent_interface* element = env->agents->get_agent_at(i);
	const auto position = element->position();
	const index_t owner = element->cell_index();
}
```

The cell values are current after `solver->initialize` and after every `solver->solve`.

### Output

```cpp
#include <micromechanics/vtk_serializer.h>

env->serializer = make_vtk_agents_serializer("output");
env->serialize_state(0.0);
```

This writes `output/micromechanics_agents.pvd` for ParaView: one point per sub-agent with `cell_index`, `cell_type` and `velocity`.

### From Another Project

```cmake
find_package(Micromechanics CONFIG REQUIRED)
target_link_libraries(my_simulation PRIVATE PhysiCore::mechanics.micromechanics)
```

## Limits

- **Forward Euler only.** The timestep must stay below a limit set by the stiffest cell type.
- **The scaling from cell to element values is for three dimensions.** In two dimensions the element values are given directly.
- **The neighbour grid is built by one thread.** The force and position loops run in parallel.
- **One kernel**, for the CPU with OpenMP.
- **The domain is a box with whole-number bounds**; walls are the only boundary condition.
- **Cells have one compartment.** A nucleus or other compartments are not modelled.
- **The list of neighbouring cells** in the cell interface is not filled.
- **No coupling yet** to the reactions-diffusion module or to cell phenotype.

## Further Reading

- `mechanics/micromechanics/docs/Parameters.md` - every parameter and how to choose it
- `mechanics/micromechanics/docs/notebooks/` - one notebook per feature, with the checks behind the numbers
- [BioFVM Implementation](BioFVM.md) - the module whose layout this one follows
