/*
 * Orbital Simulation: Earth orbiting the Sun
 * Uses Newtonian gravity and the Runge-Kutta 4th order (RK4) integrator
 * for accurate numerical integration of the equations of motion.
 *
 * Units:
 *   Distance : Astronomical Units (AU)
 *   Time     : Years
 *   Mass     : Solar masses
 */

#include <iostream>
#include <iomanip>
#include <cmath>
#include <vector>
#include <fstream>
// ── Physical constants ────────────────────────────────────────────────────────
// G in units of AU^3 / (solar_mass * year^2)
const double G         = 4.0 * M_PI * M_PI;
const double M_SUN     = 1.0;          // Solar masses
const double M_EARTH   = 3.003e-6;     // Solar masses

// ── State vector: [x, y, vx, vy] ─────────────────────────────────────────────
struct State {
    double x, y;    // position (AU)
    double vx, vy;  // velocity (AU/year)
};

// ── Gravitational acceleration on Earth due to the Sun ────────────────────────
State derivatives(const State& s) {
    double r2   = s.x * s.x + s.y * s.y;   // squared distance
    double r3   = r2 * std::sqrt(r2);       // r^3
    double ax   = -G * M_SUN * s.x / r3;
    double ay   = -G * M_SUN * s.y / r3;
    return {s.vx, s.vy, ax, ay};            // ds/dt
}

// ── RK4 integrator step ───────────────────────────────────────────────────────
State rk4Step(const State& s, double dt) {
    auto add = [](const State& a, const State& b, double h) -> State {
        return {a.x  + h * b.x,
                a.y  + h * b.y,
                a.vx + h * b.vx,
                a.vy + h * b.vy};
    };

    State k1 = derivatives(s);
    State k2 = derivatives(add(s, k1, dt / 2.0));
    State k3 = derivatives(add(s, k2, dt / 2.0));
    State k4 = derivatives(add(s, k3, dt));

    return {s.x  + (dt / 6.0) * (k1.x  + 2*k2.x  + 2*k3.x  + k4.x),
            s.y  + (dt / 6.0) * (k1.y  + 2*k2.y  + 2*k3.y  + k4.y),
            s.vx + (dt / 6.0) * (k1.vx + 2*k2.vx + 2*k3.vx + k4.vx),
            s.vy + (dt / 6.0) * (k1.vy + 2*k2.vy + 2*k3.vy + k4.vy)};
}

// ── Helper: orbital energy (should be conserved) ─────────────────────────────
double orbitalEnergy(const State& s) {
    double r  = std::sqrt(s.x*s.x + s.y*s.y);
    double v2 = s.vx*s.vx + s.vy*s.vy;
    return 0.5 * M_EARTH * v2 - G * M_SUN * M_EARTH / r;
}

// ── Helper: orbital period via Kepler's 3rd law ───────────────────────────────
double keplerPeriod(double semiMajorAxis_AU) {
    // T^2 = a^3  (in AU and years with Sun = 1 solar mass)
    return std::sqrt(semiMajorAxis_AU * semiMajorAxis_AU * semiMajorAxis_AU);
}

int main() {
    // ── Earth's initial conditions at perihelion ──────────────────────────────
    // Perihelion distance ≈ 0.9833 AU, orbital speed ≈ 6.279 AU/year
    const double x0  =  0.9833;   // AU (perihelion, on +x axis)
    const double y0  =  0.0;
    const double vx0 =  0.0;
    const double vy0 =  6.279;    // AU/year (perpendicular at perihelion)

    State earth = {x0, y0, vx0, vy0};

    // ── Simulation parameters ─────────────────────────────────────────────────
    const double dt         = 1.0 / 365.25;  // 1 day in years
    const double totalYears = 2.0;
    const int    nSteps     = static_cast<int>(totalYears / dt);
    const int    printEvery = 30;            // print every ~30 days

    double initialEnergy = orbitalEnergy(earth);

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "=================================================\n";
    std::cout << "  Earth–Sun Orbital Simulation (RK4 Integrator)\n";
    std::cout << "=================================================\n";
    std::cout << "  Semi-major axis  : ~1.000 AU\n";
    std::cout << "  Kepler period    : " << keplerPeriod(1.0) << " years\n";
    std::cout << "  Time step        : 1 day\n";
    std::cout << "  Total duration   : " << totalYears << " years\n";
    std::cout << "  Initial energy   : " << initialEnergy << " (AU^2 * M_sun / yr^2)\n";
    std::cout << "-------------------------------------------------\n";
    std::cout << std::setw(10) << "Day"
              << std::setw(12) << "x (AU)"
              << std::setw(12) << "y (AU)"
              << std::setw(14) << "r (AU)"
              << std::setw(14) << "Speed (AU/yr)"
              << std::setw(16) << "Energy Error\n";
    std::cout << "-------------------------------------------------\n";

    // ── Write CSV for plotting ────────────────────────────────────────────────
    std::ofstream csv("orbit_data.csv");
    csv << "day,x,y,r,speed,energy_error\n";

    // ── Main integration loop ─────────────────────────────────────────────────
    for (int step = 0; step <= nSteps; ++step) {
        double r     = std::sqrt(earth.x*earth.x + earth.y*earth.y);
        double speed = std::sqrt(earth.vx*earth.vx + earth.vy*earth.vy);
        double eNow  = orbitalEnergy(earth);
        double eErr  = std::abs((eNow - initialEnergy) / initialEnergy);

        // Write CSV every day
        csv << step << ","
            << earth.x << "," << earth.y << ","
            << r << "," << speed << "," << eErr << "\n";

        // Print to console every ~30 days
        if (step % printEvery == 0) {
            std::cout << std::setw(10) << step
                      << std::setw(12) << earth.x
                      << std::setw(12) << earth.y
                      << std::setw(14) << r
                      << std::setw(14) << speed
                      << std::setw(16) << eErr << "\n";
        }

        earth = rk4Step(earth, dt);
    }

    csv.close();

    // ── Summary ───────────────────────────────────────────────────────────────
    double finalEnergy = orbitalEnergy(earth);
    double relErr      = std::abs((finalEnergy - initialEnergy) / initialEnergy);
    std::cout << "-------------------------------------------------\n";
    std::cout << "Simulation complete.\n";
    std::cout << "Total energy drift over " << totalYears
              << " years: " << relErr * 100.0 << " %\n";
    std::cout << "Orbit data saved to: orbit_data.csv\n";
    std::cout << "=================================================\n";

    return 0;
}
