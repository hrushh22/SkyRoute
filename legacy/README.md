# Drone Delivery Route Optimization (v1, original)

## 🚀 Overview
This project implements a sophisticated hybrid optimization approach for drone delivery routing, combining three powerful nature-inspired algorithms to solve a complex variation of the Traveling Salesman Problem (TSP). The solution efficiently plans optimal delivery routes while with no-fly zones, battery limit and time windows defined in the setup (not yet enforced; see Results).

## ✨ Features
- **Hybrid optimization** combining Genetic Algorithm (GA), Particle Swarm Optimization (PSO), and Ant Colony Optimization (ACO)
- **Constraint definitions** (drawn or declared, not enforced in v1):
  - Battery limitations
  - No-fly zones
  - Time-window delivery requirements
- **Visual analysis** with route mapping and performance comparisons
- **Comprehensive benchmarking** of individual algorithms vs. hybrid approach

## 🧪 Algorithm Comparison
The project compares the performance of individual optimization algorithms against the hybrid approach:
- **Genetic Algorithm**: Evolution-based global optimization
- **Particle Swarm Optimization**: Collective intelligence for dynamic path adjustments
- **Ant Colony Optimization**: Pheromone-based local path refinement
- **Hybrid Approach**: Combines strengths of all three methods

## 📊 Visualization
The implementation generates visualizations for:
- Initial random routes
- Routes optimized by each individual algorithm
- Final hybrid-optimized route
- Performance comparison charts

## 🛠️ Implementation Details
```python
# Core optimization components:
- Problem setup with configurable constraints
- Population initialization and fitness evaluation
- Crossover and mutation operations
- Particle position and velocity updates
- Pheromone matrix management
- Hybrid algorithm coordination
```

## 📁 Project Structure
- `Visual2/` - Generated visualizations of routes and performance
- `Output2/` - Text logs of optimization results with timestamps

## 🚀 Getting Started
1. Clone this repository
2. Install requirements: `numpy`, `matplotlib`
3. Run the main script: `cd legacy && python main2.py`
4. Review generated visualizations and output logs

## 📝 Results
The numbers in `Output2/` come from one seeded run. v1 is a single-vehicle tour over 15 points; the no-fly zones, battery limit and time windows are defined and the zones are drawn, but the distance function does not enforce them. The v2 benchmark in the repo root re-measures these methods on instances where every constraint is enforced.

---

*This project demonstrates advanced optimization techniques for complex routing problems with practical applications in autonomous delivery systems.*
