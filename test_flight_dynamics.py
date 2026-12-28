import math
import unittest
from flight_dynamics import FlightDynamics, AircraftParameters

class FlightDynamicsTests(unittest.TestCase):
    def make(self):
        p=AircraftParameters(mass_kg=1200,wing_area_m2=18,cl_alpha_per_deg=.09,cl_max=1.4,max_thrust_n=8000)
        d=FlightDynamics(p); d.seed(90,0,3,0); return d
    def test_density_decreases_with_altitude(self):
        self.assertGreater(FlightDynamics.density(0),FlightDynamics.density(5000))
    def test_drag_and_lift_are_nonnegative_in_cruise(self):
        d=self.make(); x=d.step(.05,1000,0,0,.5)
        self.assertGreaterEqual(x['drag_n_est'],0); self.assertGreaterEqual(x['lift_n_est'],0)
    def test_thrust_increases_speed_relative_to_idle(self):
        a=self.make(); b=self.make()
        for _ in range(30): a.step(.05,1000,0,0,1); b.step(.05,1000,0,0,0)
        self.assertGreater(a.state.speed,b.state.speed)
    def test_roll_control_changes_bank(self):
        d=self.make()
        for _ in range(20): d.step(.05,1000,0,1,.5)
        self.assertGreater(d.state.bank,0)
    def test_stall_curve_is_bounded(self):
        d=self.make(); d.seed(70,0,35,0)
        x=d.step(.05,1000,0,0,.4)
        self.assertTrue(math.isfinite(x['lift_n_est']))
        self.assertLessEqual(abs(x['cl_est']),d.p.cl_max)
    def test_wind_changes_relative_airspeed(self):
        a=self.make(); b=self.make()
        xa=a.step(.05,1000,0,0,.5,wind_x=0)
        xb=b.step(.05,1000,0,0,.5,wind_x=35)
        self.assertNotAlmostEqual(xa['airspeed_mps'],xb['airspeed_mps'])
    def test_large_dt_is_bounded_and_finite(self):
        d=self.make(); x=d.step(5.0,1000,1,1,1)
        self.assertTrue(math.isfinite(d.state.speed)); self.assertTrue(math.isfinite(x['drag_n_est']))
    def test_invalid_commands_are_clamped(self):
        d=self.make(); d.step(.05,1000,99,-99,99)
        self.assertLessEqual(abs(d.state.bank),82); self.assertGreaterEqual(d.state.speed,0)

if __name__=='__main__': unittest.main()