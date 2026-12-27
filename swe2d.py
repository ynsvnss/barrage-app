"""2D shallow-water solver: finite volume, HLL Riemann solver, hydrostatic
reconstruction (Audusse et al.) for variable bed, Manning friction. SI units.
Bed features: baffle blocks (blocs chicanes) and end sill (seuil terminal)."""
import numpy as np

G = 9.81
EPS = 1e-4


def conjugate_depth(h1, fr1):
    """Belanger equation: sequent depth h2 of a hydraulic jump."""
    return 0.5 * h1 * (np.sqrt(1 + 8 * fr1 ** 2) - 1)


def jump_energy_loss(h1, h2):
    return (h2 - h1) ** 3 / (4 * h1 * h2)


def face_flux(hL, qnL, qtL, zL, hR, qnR, qtR, zR):
    """HLL flux with hydrostatic reconstruction. Returns flux (3) + pressure corrections."""
    uL = np.where(hL > EPS, qnL / np.maximum(hL, EPS), 0.0)
    vL = np.where(hL > EPS, qtL / np.maximum(hL, EPS), 0.0)
    uR = np.where(hR > EPS, qnR / np.maximum(hR, EPS), 0.0)
    vR = np.where(hR > EPS, qtR / np.maximum(hR, EPS), 0.0)
    zf = np.maximum(zL, zR)
    hLs = np.maximum(hL + zL - zf, 0.0)
    hRs = np.maximum(hR + zR - zf, 0.0)
    cL, cR = np.sqrt(G * hLs), np.sqrt(G * hRs)
    sL = np.minimum(uL - cL, uR - cR)
    sR = np.maximum(uL + cL, uR + cR)
    UL = (hLs, hLs * uL, hLs * vL)
    UR = (hRs, hRs * uR, hRs * vR)
    FL = (hLs * uL, hLs * uL ** 2 + 0.5 * G * hLs ** 2, hLs * uL * vL)
    FR = (hRs * uR, hRs * uR ** 2 + 0.5 * G * hRs ** 2, hRs * uR * vR)
    out = []
    for fl, fr, ul, ur in zip(FL, FR, UL, UR):
        mid = (sR * fl - sL * fr + sL * sR * (ur - ul)) / np.maximum(sR - sL, 1e-12)
        out.append(np.where(sL >= 0, fl, np.where(sR <= 0, fr, mid)))
    corrL = 0.5 * G * (hL ** 2 - hLs ** 2)
    corrR = 0.5 * G * (hR ** 2 - hRs ** 2)
    return out[0], out[1], out[2], corrL, corrR


class Basin:
    def __init__(self, Lx=60.0, Ly=20.0, nx=120, ny=40, h_in=1.0, q_in=12.0,
                 inlet_width=10.0, h_tail=3.0, manning=0.015,
                 sill_h=0.0, sill_from_end=4.0, sill_w=1.5,
                 block_h=0.0, block_x=12.0, block_w=1.0, n_blocks=0):
        self.Lx, self.Ly, self.nx, self.ny = Lx, Ly, nx, ny
        self.dx, self.dy = Lx / nx, Ly / ny
        self.h_in, self.u_in = h_in, q_in / h_in
        self.h_tail, self.n = h_tail, manning
        self.x = (np.arange(nx) + 0.5) * self.dx
        self.y = (np.arange(ny) + 0.5) * self.dy
        X, Y = np.meshgrid(self.x, self.y)
        self.inlet = np.abs(self.y - Ly / 2) <= inlet_width / 2
        # bed elevation
        z = np.zeros((ny, nx))
        if sill_h > 0:
            xs = Lx - sill_from_end
            z[np.abs(X - xs) <= sill_w / 2] = sill_h
        if block_h > 0 and n_blocks > 0:
            pitch = inlet_width / n_blocks
            for k in range(n_blocks):
                yc = Ly / 2 - inlet_width / 2 + (k + 0.5) * pitch
                if k % 2 == 0:  # blocks on every other slot -> classic staggered look
                    z[(np.abs(X - block_x) <= block_w / 2) & (np.abs(Y - yc) <= block_w / 2)] = block_h
        self.z = z
        self.zp = np.pad(z, 1, mode="edge")
        self.U = np.zeros((3, ny + 2, nx + 2))
        self.U[0] = np.maximum(h_tail - self.zp, 0.0)
        self.t = 0.0
        self.fr_in = self.u_in / np.sqrt(G * h_in)

    def _bc(self):
        U = self.U
        U[:, 0, :], U[:, -1, :] = U[:, 1, :], U[:, -2, :]
        U[2, 0, :], U[2, -1, :] = -U[2, 1, :], -U[2, -2, :]
        U[:, 1:-1, 0] = U[:, 1:-1, 1]
        U[1, 1:-1, 0] = -U[1, 1:-1, 1]
        U[0, 1:-1, 0][self.inlet] = self.h_in
        U[1, 1:-1, 0][self.inlet] = self.h_in * self.u_in
        U[2, 1:-1, 0][self.inlet] = 0.0
        U[:, 1:-1, -1] = U[:, 1:-1, -2]
        U[0, 1:-1, -1] = np.maximum(self.h_tail - self.zp[1:-1, -1], 0.0)

    def step(self, cfl=0.4):
        self._bc()
        U, zp = self.U, self.zp
        h = U[0]
        wet = h > EPS
        sp = np.sqrt(U[1] ** 2 + U[2] ** 2) / np.maximum(h, EPS) + np.sqrt(G * np.maximum(h, 0))
        dt = cfl * min(self.dx, self.dy) / max(sp[wet].max(), 1e-6)
        s = (slice(1, -1), slice(None, -1)), (slice(1, -1), slice(1, None))
        Fh, Fn, Ft, cLx, cRx = face_flux(U[0][s[0]], U[1][s[0]], U[2][s[0]], zp[s[0]],
                                         U[0][s[1]], U[1][s[1]], U[2][s[1]], zp[s[1]])
        t_ = (slice(None, -1), slice(1, -1)), (slice(1, None), slice(1, -1))
        Gh, Gn, Gt, cLy, cRy = face_flux(U[0][t_[0]], U[2][t_[0]], U[1][t_[0]], zp[t_[0]],
                                         U[0][t_[1]], U[2][t_[1]], U[1][t_[1]], zp[t_[1]])
        c = U[:, 1:-1, 1:-1]
        rx, ry = dt / self.dx, dt / self.dy
        c[0] -= rx * (Fh[:, 1:] - Fh[:, :-1]) + ry * (Gh[1:] - Gh[:-1])
        c[1] -= rx * ((Fn[:, 1:] + cLx[:, 1:]) - (Fn[:, :-1] + cRx[:, :-1])) + ry * (Gt[1:] - Gt[:-1])
        c[2] -= rx * (Ft[:, 1:] - Ft[:, :-1]) + ry * ((Gn[1:] + cLy[1:]) - (Gn[:-1] + cRy[:-1]))
        hh = np.maximum(c[0], EPS)
        speed = np.sqrt(c[1] ** 2 + c[2] ** 2) / hh
        fac = 1.0 / (1.0 + dt * G * self.n ** 2 * speed / hh ** (4 / 3))
        c[1] *= fac
        c[2] *= fac
        c[0] = np.maximum(c[0], 0.0)
        dry = c[0] < EPS
        c[1][dry] = 0.0
        c[2][dry] = 0.0
        self.t += dt
        return dt

    def run(self, t_end, progress=None):
        while self.t < t_end:
            self.step()
            if progress:
                progress(min(self.t / t_end, 1.0))

    def flux_ratio(self):
        """Débit sortant / débit entrant (calculés sur les colonnes de cellules extrêmes).
        Proche de 1 : régime établi. Sert de contrôle de convergence."""
        qin = self.U[1, 1:-1, 1].sum() * self.dy
        qout = self.U[1, 1:-1, -2].sum() * self.dy
        return float(qout / qin) if abs(qin) > 1e-9 else float("nan")

    def fields(self):
        h = self.U[0, 1:-1, 1:-1]
        hs = np.maximum(h, EPS)
        u, v = self.U[1, 1:-1, 1:-1] / hs, self.U[2, 1:-1, 1:-1] / hs
        fr = np.sqrt(u ** 2 + v ** 2) / np.sqrt(G * hs)
        fr[h < 0.02] = 0.0
        return h, u, v, fr
