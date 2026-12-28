"""Stage 10 educational flight dynamics model (estimated, not certified).

The model couples aerodynamic forces to translational motion and uses damped
rotational dynamics for roll, pitch and yaw. It is a compact 6-DOF-inspired
model in the host game's heading/pitch/bank coordinate convention, not a
validated high-fidelity rigid-body solver.
"""
from dataclasses import dataclass
import math

def _clamp(x, lo, hi): return max(lo, min(hi, x))
def _wrap_deg(x): return (x + 180.0) % 360.0 - 180.0

@dataclass
class AircraftParameters:
    mass_kg: float = 1800.0
    wing_area_m2: float = 24.0
    span_m: float = 11.0
    chord_m: float = 2.2
    cd0: float = 0.030
    induced_k: float = 0.055
    cl_alpha_per_deg: float = 0.085
    cl_max: float = 1.35
    max_thrust_n: float = 9500.0
    ixx: float = 2400.0
    iyy: float = 3900.0
    izz: float = 5200.0
    roll_authority: float = 1.0
    pitch_authority: float = 1.0
    yaw_authority: float = 0.7

@dataclass
class FlightState:
    speed: float = 0.0
    heading: float = 0.0
    pitch: float = 0.0
    bank: float = 0.0
    roll_rate: float = 0.0
    pitch_rate: float = 0.0
    yaw_rate: float = 0.0
    vertical_speed: float = 0.0
    flight_path_angle: float = 0.0
    load_factor: float = 1.0

class FlightDynamics:
    """Fixed-substep force/moment integrator using SI units internally."""
    def __init__(self, params=None, fixed_dt=1.0/120.0):
        self.p = params or AircraftParameters()
        self.fixed_dt = fixed_dt
        self.accumulator = 0.0
        self.state = FlightState()
        self.last = {}

    @staticmethod
    def density(altitude_m):
        h=_clamp(float(altitude_m),0.0,20000.0)
        if h <= 11000.0:
            t=max(216.65,288.15-0.0065*h)
            pressure=101325.0*(t/288.15)**5.2558797
        else:
            t=216.65
            p11=22632.06
            pressure=p11*math.exp(-9.80665*(h-11000.0)/(287.05*t))
        return pressure/(287.05*t)

    def seed(self, speed, heading, pitch, bank, vertical_speed=0.0):
        v=max(0.0,float(speed)); vs=float(vertical_speed)
        gamma=math.degrees(math.asin(_clamp(vs/max(v,1.0),-0.95,0.95)))
        self.state=FlightState(v,float(heading),float(pitch),float(bank),
                               0.0,0.0,0.0,vs,gamma,1.0)
        self.accumulator=0.0

    def step(self, dt, altitude_m, pitch_cmd, roll_cmd, throttle, wind_x=0.0, wind_z=0.0,
             gust_pitch=0.0, gust_roll=0.0, engine_health=1.0, control_health=1.0,
             wing_balance=0.0, thrust_scale=1.0):
        s,p=self.state,self.p
        dt=_clamp(float(dt),0.0,0.25)
        if dt <= 0: return self.last
        self.accumulator=min(self.accumulator+dt,0.25)
        n=min(30,int(self.accumulator/self.fixed_dt))
        if n < 1: return self.last
        h=self.fixed_dt
        self.accumulator-=n*h
        for _ in range(n):
            hr=math.radians(s.heading); pr=math.radians(s.pitch)
            vx=math.sin(hr)*math.cos(pr)*s.speed
            vy=math.sin(pr)*s.speed
            vz=math.cos(hr)*math.cos(pr)*s.speed
            rvx,rvz=vx-wind_x,vz-wind_z
            airspeed=max(0.0,math.sqrt(rvx*rvx+vy*vy+rvz*rvz))
            rho=self.density(altitude_m); q=0.5*rho*airspeed*airspeed
            gamma=s.flight_path_angle
            alpha=_clamp(s.pitch-gamma,-25.0,35.0)
            cl_linear=0.20+p.cl_alpha_per_deg*alpha
            stall_angle=14.0
            if abs(alpha)>stall_angle:
                excess=abs(alpha)-stall_angle
                cl=math.copysign(min(p.cl_max*0.78,max(0.15,p.cl_max-0.055*excess)),alpha)
                stall_factor=_clamp(1.0-excess/28.0,0.35,1.0)
            else:
                cl=_clamp(cl_linear,-0.55,p.cl_max); stall_factor=1.0
            cd=p.cd0+p.induced_k*cl*cl+max(0.0,abs(alpha)-stall_angle)*0.0025
            lift=q*p.wing_area_m2*cl*stall_factor
            drag=q*p.wing_area_m2*cd
            weight=p.mass_kg*9.80665
            thrust=max(0.0,throttle)*p.max_thrust_n*_clamp(engine_health,0.0,1.0)*thrust_scale
            # Force balance along flight path; wind is included in aerodynamic speed.
            accel=(thrust-drag)/max(p.mass_kg,1.0)-9.80665*math.sin(math.radians(gamma))
            s.speed=max(0.0,s.speed+accel*h)
            # Lift changes flight-path angle; bounded integration avoids singular low-speed response.
            gamma_rate=(lift*math.cos(math.radians(s.bank))-weight*math.cos(math.radians(gamma))) / max(p.mass_kg*max(airspeed,25.0),1.0)
            gamma=_clamp(gamma+math.degrees(gamma_rate)*h,-35.0,35.0)
            s.flight_path_angle=gamma
            # Control moments with angular inertia and aerodynamic damping.
            authority=_clamp(control_health,0.0,1.0)*_clamp(airspeed/65.0,0.18,1.5)
            roll_target=_clamp(roll_cmd,-1,1)*95.0*authority+wing_balance
            pitch_target=_clamp(pitch_cmd,-1,1)*42.0*authority+gust_pitch
            roll_acc=(roll_target-s.roll_rate)*3.2*p.roll_authority - 1.15*s.roll_rate
            pitch_acc=(pitch_target-s.pitch_rate)*2.4*p.pitch_authority - 0.95*s.pitch_rate
            yaw_target=math.degrees(9.80665*math.tan(math.radians(_clamp(s.bank,-75,75)))/max(airspeed,30.0))
            yaw_acc=(yaw_target-s.yaw_rate)*1.8*p.yaw_authority-0.8*s.yaw_rate
            s.roll_rate+=roll_acc*h; s.pitch_rate+=pitch_acc*h; s.yaw_rate+=yaw_acc*h
            s.bank=_clamp(s.bank+s.roll_rate*h+gust_roll*h,-82.0,82.0)
            s.pitch=_clamp(s.pitch+s.pitch_rate*h,-50.0,50.0)
            s.heading=(s.heading+s.yaw_rate*h)%360.0
            # Flight path responds to lift; pitch attitude remains a separate state.
            s.vertical_speed=s.speed*math.sin(math.radians(gamma))
            s.load_factor=lift*math.cos(math.radians(s.bank))/max(weight,1.0)
            # Store compact diagnostics for the Engineering Lab.
            self.last={'airspeed_mps':airspeed,'density_kg_m3':rho,'dynamic_pressure_pa':q,
                       'angle_of_attack_deg':alpha,'sideslip_deg':0.0,'cl_est':cl,'cd_est':cd,
                       'lift_n_est':lift,'drag_n_est':drag,'thrust_n_est':thrust,
                       'roll_rate_dps':s.roll_rate,'pitch_rate_dps':s.pitch_rate,
                       'yaw_rate_dps':s.yaw_rate,'load_factor_g':s.load_factor,
                       'vertical_accel_mps2':gamma_rate*max(airspeed,25.0),
                       'stall_margin_deg':stall_angle-abs(alpha)}
        return self.last