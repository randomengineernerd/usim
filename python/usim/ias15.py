"""usim IAS15 — 15th-order adaptive Gauss-Radau integrator.

Implemented from the reference implementation, not from memory: the constants
and the predictor-corrector structure follow REBOUND 5.2.3
(src/integrator_ias15.c), which implements Rein & Spiegel (2015) and Everhart
(1985). The Gauss-Radau spacings, the interpolation coefficients and the
recurrence for the g/b coefficients are theirs; the code here is a
reimplementation over the same interface as the other usim integrators.

Differences from REBOUND, all deliberate:
  * b and g start at zero on every step instead of being predicted from the
    previous step. The corrector converges to the same fixed point; it just
    needs an iteration or two more.
  * Adaptive mode is GLOBAL (max|b6| / max|a|), not the PRS23 criterion that
    became REBOUND's default in 2024. Both are in the reference; GLOBAL is the
    formulation in the paper and is easier to verify term by term.
  * No compensated-summation buffers; usim's force model already accumulates
    with Neumaier compensation.

Units: AU, year, solar mass, G = 4*pi^2.
"""

from __future__ import annotations

import numpy as np

from .oracle import accelerations

# Gauss-Radau spacings on [0, 1].
H = np.array([
    0.0,
    0.0562625605369221464656521910318,
    0.180240691736892364987579942780,
    0.352624717113169637373907769648,
    0.547153626330555383001448554766,
    0.734210177215410531523210605558,
    0.885320946839095768090359771030,
    0.977520613561287501891174488626,
])

# Differences of the spacings, 28 values, consumed in order.
RR = np.array([
    0.0562625605369221464656522, 0.1802406917368923649875799, 0.1239781311999702185219278,
    0.3526247171131696373739078, 0.2963621565762474909082556, 0.1723840253762772723863278,
    0.5471536263305553830014486, 0.4908910657936332365357964, 0.3669129345936630180138686,
    0.1945289092173857456275408, 0.7342101772154105315232106, 0.6779476166784883850575584,
    0.5539694854785181665356307, 0.3815854601022408941493028, 0.1870565508848551485217621,
    0.8853209468390957680903598, 0.8290583863021736216247076, 0.7050802551022034031027798,
    0.5326962297259261307164520, 0.3381673205085403850889112, 0.1511107696236852365671492,
    0.9775206135612875018911745, 0.9212580530243653554255223, 0.7972799218243951369035945,
    0.6248958964481178645172667, 0.4303669872307321188897259, 0.2433104363458769703679639,
    0.0921996667221917338008147,
])

# Corrector weights for b, 21 values.
C = np.array([
    -0.0562625605369221464656522, 0.0101408028300636299864818, -0.2365032522738145114532321,
    -0.0035758977292516175949345, 0.0935376952594620658957485, -0.5891279693869841488271399,
    0.0019565654099472210769006, -0.0547553868890686864408084, 0.4158812000823068616886219,
    -1.1362815957175395318285885, -0.0014365302363708915424460, 0.0421585277212687077072973,
    -0.3600995965020568122897665, 1.2501507118406910258505441, -1.8704917729329500633517991,
    0.0012717903090268677492943, -0.0387603579159067703699046, 0.3609622434528459832253398,
    -1.4668842084004269643701553, 2.9061362593084293014237913, -2.7558127197720458314421588,
])

# Predictor weights for g, 21 values.
D = np.array([
    0.0562625605369221464656522, 0.0031654757181708292499905, 0.2365032522738145114532321,
    0.0001780977692217433881125, 0.0457929855060279188954539, 0.5891279693869841488271399,
    0.0000100202365223291272096, 0.0084318571535257015445000, 0.2535340690545692665214616,
    1.1362815957175395318285885, 0.0000005637641639318207610, 0.0015297840025004658189490,
    0.0978342365324440053653648, 0.8752546646840910912297246, 1.8704917729329500633517991,
    0.0000000317188154017613665, 0.0002762930909826476593130, 0.0360285539837364596003871,
    0.5767330002770787313544596, 2.2485887607691597933926895, 2.7558127197720458314421588,
])

W = np.array([
    0.03125, 0.185358154802979278540728972807180754479812609,
    0.304130620646785128975743291458180383736715043, 0.376517545389118556572129261157225608762708603,
    0.391572167452493593082499533303669362149363727, 0.347014795634501068709955597003528601733139176,
    0.249647901329864963257869294715235590174262844, 0.114508814744257199342353731044292225247093225,
])

SAFETY_FACTOR = 0.25  # maximum step decrease; also the growth clamp
PC_TOL = 1e-16        # predictor-corrector convergence target


def _sqrt7(x: float) -> float:
    return x ** (1.0 / 7.0)


def _predict_positions(x, v, a0, b, dt, hn):
    """Positions at normalised offset hn, from the polynomial in b (Horner form)."""
    s = b[6]
    for j in range(6, 0, -1):
        s = s * (hn * (j + 1) / (j + 3)) + b[j - 1]
    return x + dt * hn * (v + (dt * hn / 2.0) * (a0 + (hn / 3.0) * s))


def _predict_velocities(x, v, a0, b, dt, hn):
    """Velocities at normalised offset hn. Needed only for velocity-dependent forces."""
    s = b[6]
    for j in range(6, 0, -1):
        s = s * (hn * (j + 1) / (j + 2)) + b[j - 1]
    return v + dt * hn * (a0 + (hn / 2.0) * s)


def ias15_step(x, v, m, a0, dt, epsilon=1e-9, softening=0.0, max_iter=20):
    """One IAS15 attempt.

    Returns (x_new, v_new, a_new, dt_next, accepted). When accepted is False the
    returned state is the unchanged input and dt_next is the smaller step to
    retry with.
    """
    b = np.zeros((7,) + x.shape)
    g = np.zeros((7,) + x.shape)

    at_last = a0
    pc_error = 1e300
    pc_error_last = 2.0

    for it in range(max_iter):
        if pc_error < PC_TOL:
            break
        if it > 2 and pc_error_last <= pc_error:
            break
        pc_error_last = pc_error

        for stage in range(1, 8):
            hn = H[stage]
            xs = _predict_positions(x, v, a0, b, dt, hn)
            at = accelerations(xs, m, softening)
            gk = at - a0

            # Recurrence for g_{stage-1}: nested division by RR, subtracting
            # the previous g coefficients on the way down.
            start = (stage - 1) * stage // 2
            acc = gk
            for j in range(stage):
                acc = acc / RR[start + j]
                if j < stage - 1:
                    acc = acc - g[j]

            delta = acc - g[stage - 1]
            g[stage - 1] = acc

            # b update: the lower coefficients take the c weights, the leading
            # one takes the full delta.
            base = (stage - 2) * (stage - 1) // 2
            for j in range(stage - 1):
                b[j] += delta * C[base + j]
            b[stage - 1] += delta

            at_last = at

            if stage == 7:
                # GLOBAL adaptive criterion: relative change in the highest
                # coefficient, scaled by the largest acceleration.
                max_a = np.abs(at_last).max()
                max_db = np.abs(delta).max()
                pc_error = max_db / max_a if max_a > 0 else 0.0

    # --- error estimate and next timestep -------------------------------
    max_a = np.abs(at_last).max()
    max_b6 = np.abs(b[6]).max()
    integrator_error = max_b6 / max_a if max_a > 0 else np.inf

    if np.isfinite(integrator_error) and integrator_error > 0.0:
        dt_new = _sqrt7(epsilon / integrator_error) * dt
    else:
        dt_new = dt / SAFETY_FACTOR

    if abs(dt_new / dt) < SAFETY_FACTOR:
        return x, v, a0, dt_new, False

    if abs(dt_new / dt) > 1.0 and dt_new / dt > 1.0 / SAFETY_FACTOR:
        dt_new = dt / SAFETY_FACTOR

    # --- accepted: apply the polynomial to get the new state -------------
    x_new = x + v * dt + a0 * (dt * dt / 2.0)
    v_new = v + a0 * dt
    for k in range(7):
        x_new = x_new + b[k] * (dt * dt / ((k + 2) * (k + 3)))
        v_new = v_new + b[k] * (dt / (k + 2))

    a_new = accelerations(x_new, m, softening)
    return x_new, v_new, a_new, dt_new, True


def ias15_integrate(x, v, m, tmax, epsilon=1e-9, softening=0.0, dt0=None, max_steps=1000000):
    """Integrate from 0 to tmax, honouring tmax exactly on the last step."""
    if dt0 is None:
        # Start from a small fraction of the shortest dynamical time.
        acc = accelerations(x, m, softening)
        a = np.abs(acc).max()
        vmax = np.abs(v).max()
        dt0 = min(1e-3, 1e-3 * vmax / a) if a > 0 and vmax > 0 else 1e-3

    a0 = accelerations(x, m, softening)
    t = 0.0
    dt = dt0
    accepted = rejected = 0

    while t < tmax:
        h = min(dt, tmax - t)
        xn, vn, an, dt_next, ok = ias15_step(x, v, m, a0, h, epsilon, softening)
        if not ok:
            rejected += 1
            dt = dt_next
            continue
        x, v, a0 = xn, vn, an
        t += h
        accepted += 1
        dt = dt_next
        if accepted + rejected > max_steps:
            raise RuntimeError("IAS15 exceeded the step budget")

    return x, v, accepted, rejected
