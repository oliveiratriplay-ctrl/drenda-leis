# -*- coding: utf-8 -*-
"""Leis que são SOMAS de termos com coeficientes (e frações de somas). Sem LLM, sem rede.

O motor principal (lei.py) acha bem leis de produto e potência. Leis como
    x' = 20 - x - x*y/(1 + 0.5*x**2)        ou       y' = 2*y - x*y - y**2
são somas de vários pedaços, cada um com seu número. Aqui a Drenda:
 1. Monta peças com as grandezas (x, x², 1/x, sen x, cos x, sen(x-y), ...) e produtos de até 3 peças.
 2. Procura em feixe (beam search) o menor grupo de peças cuja soma, com coeficientes ajustados, explica o alvo.
    Para frações, usa a forma "multiplicada": y·(1 + c·d) = soma de termos  ->  continua sendo uma conta linear.
 3. Arredonda cada coeficiente para o número simples mais próximo que cabe na incerteza (inteiro, fração, decimal curto).
 4. Confere em medidas que ela separou e não usou.
    Sem ruído: só responde "sei" se o erro nas separadas for menor que 1e-7 do tamanho do alvo.
    Com ruído: escolhe pelo equilíbrio erro x tamanho (BIC), confere nas separadas e olha se o erro que sobrou ainda
    tem padrão (se tem, diz "não sei").
"""
import itertools
import math
import time
from fractions import Fraction

import numpy as np

TOL_EXATA = 1e-7
SOBRA_MAX = 0.03
DEPURA = False
PENAL = 5.0
MAX_TERMOS_RUIDO = 7
R2_MIN_FALTA = math.sqrt(0.05)   # a fórmula precisa explicar pelo menos 95% da variação (R² >= 0,95) nas medidas separadas
Z_ESTRUTURA = 4.5     # mesmo limite do lei.py: erros com padrão ao longo de uma grandeza = a lei não é essa


def _atomos(X, nomes):
    """Peças de uma grandeza (e de pares). Devolve lista de (texto, valores, custo)."""
    n = X.shape[1]
    A = []
    for j in range(n):
        x = X[:, j]; v = nomes[j]
        A += [(v, x, 1), (f'{v}**2', x ** 2, 2), (f'{v}**3', x ** 3, 3)]
        if np.all(np.abs(x) > 1e-9):
            A += [(f'1/{v}', 1 / x, 2), (f'{v}**(-2)', x ** -2.0, 3)]
        if np.all(x > 0):
            A += [(f'sqrt({v})', np.sqrt(x), 2), (f'log({v})', np.log(x), 2)]
        s, c = np.sin(x), np.cos(x)
        A += [(f'sin({v})', s, 2), (f'cos({v})', c, 2)]
        if np.all(np.abs(s) > 1e-6): A.append((f'1/sin({v})', 1 / s, 3))
        if np.all(np.abs(c) > 1e-6): A.append((f'1/cos({v})', 1 / c, 3))
        if np.max(np.abs(x)) < 30:
            A += [(f'exp({v})', np.exp(x), 2), (f'exp(-{v})', np.exp(-x), 3)]
        A.append((f'tanh({v})', np.tanh(x), 2))
    if n <= 4:
        for i, j in itertools.combinations(range(n), 2):
            a, b = nomes[i], nomes[j]
            for f, nm in ((np.sin, 'sin'), (np.cos, 'cos')):
                A.append((f'{nm}({a}-{b})', f(X[:, i] - X[:, j]), 4))
                A.append((f'{nm}({a}+{b})', f(X[:, i] + X[:, j]), 4))
    return A


def _biblioteca(X, nomes, max_col=6000):
    """Termos = 1, peças, produtos de 2 e (com poucas grandezas) de 3 peças. Tira repetidos pelos valores."""
    n = X.shape[1]
    A = _atomos(X, nomes)
    T = [('1', np.ones(len(X)), 0)] + A
    prod_ok = lambda p: True
    polis = [a for a in A if not any(k in a[0] for k in ('sin', 'cos', 'exp', 'tanh', 'log', 'sqrt'))]
    base2 = A if n <= 5 else polis
    for (t1, v1, c1), (t2, v2, c2) in itertools.combinations(base2, 2):
        if t1.split('**')[0].lstrip('1/') == t2.split('**')[0].lstrip('1/') and '(' not in t1 + t2: continue
        T.append((f'{t1}*{t2}', v1 * v2, c1 + c2))
    if n <= 3:
        for a, b, c in itertools.combinations(A, 3):
            if a[2] + b[2] + c[2] > 7: continue
            T.append((f'{a[0]}*{b[0]}*{c[0]}', a[1] * b[1] * c[1], a[2] + b[2] + c[2]))
    T.sort(key=lambda t: t[2])
    out, vistos = [], set()
    for t, v, c in T:
        if not np.all(np.isfinite(v)): continue
        s = float(np.std(v))
        if t != '1' and s < 1e-12: continue
        k = np.round(v[:16] / (np.max(np.abs(v[:16])) + 1e-300), 9).tobytes()
        if k in vistos: continue
        vistos.add(k); out.append((t, v, c))
        if len(out) >= max_col: break
    return out


def _simples(c, tol):
    """Número simples mais curto dentro de c ± tol: inteiro, fração (den <= 12), decimal de 1 a 3 algarismos, k·pi."""
    if abs(c) <= tol: return 0.0, '0'
    cands = []
    for den in range(1, 13):
        num = round(c * den)
        if num and abs(num / den - c) <= tol:
            cands.append((len(str(num)) + (len(str(den)) if den > 1 else 0), num / den,
                          str(num) if den == 1 else f'({num}/{den})'))
            break
    for d in range(1, 4):
        e = d - 1 - int(math.floor(math.log10(abs(c))))
        v = round(c, e)
        if v and abs(v - c) <= tol:
            cands.append((d + 1, v, repr(v)))
            break
    for den in (1, 2, 3, 4, 6):
        num = round(c / math.pi * den)
        if num and abs(num * math.pi / den - c) <= tol:
            cands.append((3 + len(str(num)) + (len(str(den)) if den > 1 else 0), num * math.pi / den,
                          f'({num}*pi/{den})' if den > 1 else f'({num}*pi)'))
            break
    if not cands: return None
    cands.sort(key=lambda z: z[0])
    return cands[0][1], cands[0][2]


def _monomios(X, nomes, grau=3, negativos=True):
    """Monômios x^a·y^b·... com expoentes de -2 a 3 e grau total (soma dos módulos) até 'grau'."""
    n = X.shape[1]
    exps_v = [e for e in range(-2, 4) if negativos or e >= 0]
    out = [('1', np.ones(len(X)), 0)]
    for ex in itertools.product(exps_v, repeat=n):
        g = sum(abs(e) for e in ex)
        if g == 0 or g > grau: continue
        if any(e < 0 and not np.all(np.abs(X[:, j]) > 1e-9) for j, e in enumerate(ex)): continue
        v = np.ones(len(X)); t = []
        for j, e in enumerate(ex):
            if e:
                v = v * X[:, j] ** float(e); t.append(nomes[j] if e == 1 else f'{nomes[j]}**({e})')
        out.append(('*'.join(t), v, g))
    return out


def _pequenas(X, nomes):
    """Bibliotecas pequenas, uma dentro da outra, para o ajuste de todos os termos de uma vez (sem busca)."""
    n = X.shape[1]
    if n > 4: return []
    M1 = _monomios(X, nomes, grau=3, negativos=False)
    M2 = _monomios(X, nomes, grau=3, negativos=True)
    at = [a for a in _atomos(X, nomes) if any(k in a[0] for k in ('sin', 'cos', 'exp', 'tanh', 'log', 'sqrt'))]
    lin = [m for m in M1 if m[2] <= 1]
    prod = [(f'{m[0]}*{a[0]}' if m[0] != '1' else a[0], m[1] * a[1], m[2] + a[2]) for m in lin for a in at]
    libs = [M1, M2, M1 + at, M2 + prod]
    return [L for L in libs if len(L) < 0.5 * len(X)]


def _ajusta(F, y, idx):
    A = F[:, idx]
    sol, *_ = np.linalg.lstsq(A, y, rcond=None)
    r = y - A @ sol
    return sol, float(r @ r)


def _texto(lib, idx, coefs, den_idx=(), den_coefs=(), den_lib=None):
    num = '+'.join(f'({ct})*({lib[i][0]})' if lib[i][0] != '1' else f'({ct})' for i, ct in zip(idx, coefs)) or '0'
    if not den_idx: return num
    den = '1+' + '+'.join(f'({ct})*({den_lib[i][0]})' for i, ct in zip(den_idx, den_coefs))
    return f'({num})/({den})'


def descobrir_termos(X, y, nomes, tempo=10.0, semente=0, ruido=None, max_termos=6, feixe=24, ramos=12):
    """Devolve dict(estado='OK', formula, certeza, ...) ou dict(estado='NAO_SEI').
    ruido: None = decide sozinha (olha se o melhor ajuste exato fecha)."""
    t0 = time.time()
    X = np.asarray(X, float); y = np.asarray(y, float)
    N = len(y)
    r = np.random.default_rng(semente)
    perm = r.permutation(N)
    nc = max(N // 3, min(20, N // 2))   # poucas medidas: separa metade (antes: 20 fixas, e com 20 medidas não sobrava nenhuma)
    ic, ib = perm[:nc], perm[nc:]
    ib_s = ib[:2000]                     # busca em até 2000 medidas
    try:
        lib = _biblioteca(X[ib_s], nomes)
    except MemoryError:
        return dict(estado='NAO_SEI', motivo='memória')
    if len(lib) < 2: return dict(estado='NAO_SEI', motivo='sem peças')
    F = np.column_stack([v for _, v, _ in lib])
    yb = y[ib_s]
    escala = float(np.std(y)) or 1.0
    Fn = F - F.mean(0); nrm = np.sqrt((Fn * Fn).sum(0)); nrm[nrm == 0] = np.inf

    # colunas para frações: y*d (forma multiplicada). Denominadores pequenos: peças de custo <= 3 e produtos de 2 peças polinomiais
    den_lib = [t for t in lib[1:] if t[2] <= 4][:400]
    D = np.column_stack([-yb * v for _, v, _ in den_lib]) if den_lib else np.zeros((len(yb), 0))

    def avalia_txt(txt, Xm):
        env = {k: getattr(np, k) for k in ('sin', 'cos', 'tan', 'exp', 'log', 'sqrt', 'tanh')}
        env['pi'] = math.pi
        for j, nm in enumerate(nomes): env[nm] = Xm[:, j]
        with np.errstate(all='ignore'):
            return eval(txt, {'__builtins__': {}}, env) * np.ones(len(Xm))

    def erro_sep(txt):
        try:
            p = avalia_txt(txt, X[ic])
        except Exception:
            return float('inf')
        if not np.all(np.isfinite(p)): return float('inf')
        return float(np.sqrt(np.mean((p - y[ic]) ** 2)))

    def erro_max_sep(txt):
        try:
            p = avalia_txt(txt, X[ic])
        except Exception:
            return float('inf')
        if not np.all(np.isfinite(p)): return float('inf')
        return float(np.max(np.abs(p - y[ic]))) / escala

    def arredonda(G, alvo, idx, n_num, sol, rss, exato, fator=3.0):
        """Fixa coeficientes um a um (o mais certo primeiro) no número simples compatível. Devolve textos ou None."""
        k = len(idx)
        A = G[:, idx]
        gl = max(1, len(alvo) - k)
        fixos = [None] * k
        resto = alvo.copy()
        while True:
            livres = [i for i in range(k) if fixos[i] is None]
            if not livres: break
            sol_l, *_ = np.linalg.lstsq(A[:, livres], resto, rcond=None)
            res = resto - A[:, livres] @ sol_l
            cov = np.linalg.pinv(A[:, livres].T @ A[:, livres]) * max(float(res @ res) / gl, 1e-300)
            se = np.sqrt(np.maximum(np.diag(cov), 0))
            rel = se / (np.abs(sol_l) + 1e-300)
            j = int(np.argmin(rel))
            tol = (1e-6 * abs(sol_l[j]) + 1e-9 + 3 * se[j]) if exato else fator * se[j] + 1e-12
            s = _simples(float(sol_l[j]), tol)
            if s is None:
                fixos[livres[j]] = (float(sol_l[j]), repr(float(sol_l[j])), False)
            else:
                fixos[livres[j]] = (s[0], s[1], True)
            resto = resto - fixos[livres[j]][0] * A[:, livres[j]]
        return fixos

    cand = []   # (bic, txt, n_termos, reconhecidas)

    def _sk(G, alvo, idx, n_num, sol):
        """Fração com ruído: a forma multiplicada y·(1+c·d) = soma dá peso maior onde o denominador é grande e puxa os
        números para longe dos verdadeiros. Repesa cada medida por 1/(1+c·d) e ajusta de novo (iteração de
        Sanathanan–Koerner): os números convergem para o ajuste do erro de verdade. Devolve (sol, pesos, rss_real) ou None."""
        den_i_ = [p for p, i in enumerate(idx) if i >= n_num]
        if not den_i_: return None
        with np.errstate(all='ignore'):
            dcols = [-G[:, idx[p]] / alvo for p in den_i_]
        if not all(np.all(np.isfinite(dc)) for dc in dcols): return None
        for _ in range(12):
            den = 1 + sum(sol[p] * dc for p, dc in zip(den_i_, dcols))
            if np.any(np.abs(den) < 1e-6): return None
            w = 1.0 / np.abs(den)
            sol_n, _ = _ajusta(G * w[:, None], alvo * w, idx)
            fim_ = np.max(np.abs(sol_n - sol)) < 1e-10 * (1 + np.max(np.abs(sol)))
            sol = sol_n
            if fim_: break
        den = 1 + sum(sol[p] * dc for p, dc in zip(den_i_, dcols))
        if np.any(np.abs(den) < 1e-6): return None
        num = sum(sol[p] * G[:, i] for p, i in enumerate(idx) if i < n_num)
        r = alvo - num / den
        return sol, 1.0 / np.abs(den), float(r @ r)

    def tenta(G, alvo, idx, n_num, exato):
        sol, rss = _ajusta(G, alvo, idx)
        if not exato:
            sk = _sk(G, alvo, idx, n_num, sol)
            if sk is not None:
                w = sk[1]
                G = G * w[:, None]; alvo = alvo * w
                sol, rss = _ajusta(G, alvo, idx)
        num_i = [i for i in idx if i < n_num]
        den_i = [i - n_num for i in idx if i >= n_num]

        def monta(fx):
            cn = [fx[p][1] for p, i in enumerate(idx) if i < n_num]
            cd = [fx[p][1] for p, i in enumerate(idx) if i >= n_num]
            return _texto(lib, num_i, cn, den_i, cd, den_lib), all(f[2] for f in fx), sum(len(f[1]) if f[2] else 40 for f in fx)   # tamanho dos números

        fx = arredonda(G, alvo, idx, n_num, sol, rss, exato)
        if fx is None: return None
        txt, rec, nrec = monta(fx)
        if not exato:
            # Com ruído a margem de 3 desvios às vezes fixa um número errado primeiro e empurra os outros.
            # Tenta margens maiores e fica com a versão de números mais simples que não erra mais (nas medidas da
            # busca) do que o ajuste livre, descontado o custo de ter fixado os números.
            def rss_txt(t):
                try:
                    p = avalia_txt(t, X[ib_s])
                except Exception:
                    return float('inf')
                if not np.all(np.isfinite(p)): return float('inf')
                return float(np.sum((p - yb) ** 2))
            m_ = len(yb)
            livre = float(np.sum((G[:, idx] @ sol - alvo) ** 2))   # erro (já com pesos) do ajuste livre
            r3 = rss_txt(txt)
            limite = r3 * (1 + 2.0 * len(idx) / m_)
            for fator in (5.0, 8.0):
                fx2 = arredonda(G, alvo, idx, n_num, sol, rss, exato, fator)
                if fx2 is None: continue
                t2, rec2, nrec2 = monta(fx2)
                if nrec2 < nrec and rss_txt(t2) <= limite:
                    txt, rec, nrec = t2, rec2, nrec2
        return txt, rec, sol

    def rss_real(G, n_num, sup, sol, dvals):
        """Erro de verdade da fórmula (para frações, prevê dividindo; não usa o y do lado direito)."""
        num = np.zeros(len(yb)); den = np.ones(len(yb))
        for i, c in zip(sup, sol):
            if i < n_num: num += c * G[:, i]
            else: den += c * dvals[i - n_num]
        if np.any(np.abs(den) < 1e-6): return None
        p = num / den
        if not np.all(np.isfinite(p)): return None
        r = yb - p
        return float(r @ r)

    def busca(G, alvo, n_num, exato, fim):
        """Feixe sobre os conjuntos de colunas (escolha gulosa verdadeira: quanto cada coluna NOVA reduz o erro depois
        de tirar dela o que as já escolhidas explicam). Devolve resposta exata (se exato) ou alimenta cand."""
        gn0 = np.sqrt((G * G).sum(0)); gn0[gn0 == 0] = np.inf
        Gs = G / gn0
        feixe_ = [((), alvo.copy(), float(alvo @ alvo))]
        vistos = set()
        for prof in range(1, max_termos + 1):
            novos = []
            for sup, res, _ in feixe_:
                if time.time() > fim: return None
                if sup:
                    Q, _ = np.linalg.qr(Gs[:, list(sup)])
                    Gq = Gs - Q @ (Q.T @ Gs)
                else:
                    Gq = Gs
                den = (Gq * Gq).sum(0)
                ganho = np.where(den > 1e-12, (res @ Gq) ** 2 / np.maximum(den, 1e-300), -1.0)
                ganho[list(sup)] = -1
                for c in np.argsort(-ganho)[:(ramos * 6 if prof == 1 else ramos)]:
                    if ganho[c] <= 0: break
                    s2 = tuple(sorted(sup + (int(c),)))
                    if s2 in vistos: continue
                    vistos.add(s2)
                    if n_num < G.shape[1] and not any(i < n_num for i in s2): continue
                    try:
                        sol, rss = _ajusta(G, alvo, list(s2))
                    except Exception:
                        continue
                    novos.append((s2, alvo - G[:, list(s2)] @ sol, rss))
                    if exato and rss <= (1e-9 * escala) ** 2 * len(alvo) * 100:
                        out = tenta(G, alvo, list(s2), n_num, True)
                        if out:
                            txt, rec, _ = out
                            if erro_max_sep(txt) < TOL_EXATA:
                                return txt, rec, len(s2)
                    if not exato:
                        m = len(alvo)
                        rss_r = rss_real(G, n_num, list(s2), sol, [v for _, v, _ in den_lib] if n_num < G.shape[1] else None)
                        if rss_r is None: continue
                        bic = m * math.log(max(rss_r / m, 1e-300)) + PENAL * len(s2) * math.log(m)
                        cand.append((bic, s2, n_num, G is not F))
            novos.sort(key=lambda z: z[2])
            feixe_ = novos[:feixe]
            if not feixe_: break
        return None

    fim = t0 + tempo

    def completo(L, implicito, exato):
        """Ajusta TODOS os termos da biblioteca L de uma vez e vai tirando o termo menos útil (eliminação para trás).
        Para frações, junta as colunas -y·d (d = monômios de grau <= 2). Devolve resposta exata ou alimenta cand."""
        nonlocal lib, den_lib
        Fall = np.column_stack([v for _, v, _ in L])
        Fl, Fv = Fall[:nb_], Fall[nb_:]
        nn = Fl.shape[1]
        if implicito:
            dl = [m for m in L if 0 < m[2] <= 2 and '(' not in m[0] or (m[0].count('**(-') == 0 and 0 < m[2] <= 2)]
            dl = [m for m in dl if not any(k in m[0] for k in ('sin', 'cos', 'exp', 'tanh', 'log', 'sqrt'))][:12]
            Gl = np.column_stack([Fl] + [-yb * v[:nb_] for _, v, _ in dl])
            Gv = np.column_stack([Fv] + [-yv_ * v[nb_:] for _, v, _ in dl])
        else:
            dl = []; Gl = Fl; Gv = Fv
        # sem ruído a conferência nas medidas separadas (erro < 1e-7) já barra ajuste falso: pode usar quase todas as medidas
        if Gl.shape[1] >= (0.9 if exato else 0.3) * len(yb): return None
        gn = np.sqrt((Gl * Gl).sum(0)); gn[gn == 0] = 1.0
        sup = list(range(Gl.shape[1]))
        lib_ant, den_ant = lib, den_lib
        lib, den_lib = L, dl
        try:
            while sup and time.time() < fim:
                sol, rss = _ajusta(Gl, yb, sup)
                m = len(yb)
                rv = yv_ - Gv[:, sup] @ sol
                rss_v = float(rv @ rv) * m / max(1, len(yv_))
                if exato and max(rss, rss_v) <= (1e-9 * escala) ** 2 * m * 100:
                    # tira termos que não fazem falta (coeficiente ~0) e confere
                    imp = np.abs(sol) * gn[sup]
                    sup2 = [i for i, v in zip(sup, imp) if v > 1e-7 * escala * math.sqrt(m)]
                    if sup2 and any(i < nn for i in sup2):
                        sol2, rss2 = _ajusta(Gl, yb, sup2)
                        if rss2 <= (1e-9 * escala) ** 2 * m * 100:
                            out = tenta(Gl, yb, sup2, nn, True)
                            if DEPURA: print("completo", implicito, sup2, out and out[0], out and erro_max_sep(out[0]))
                            if out and erro_max_sep(out[0]) < TOL_EXATA:
                                return out[0], out[1], len(sup2)
                if not exato and any(i < nn for i in sup):
                    rss_r = rss_real(Gl, nn, sup, sol, [v[:nb_] for _, v, _ in dl] if dl else None)
                    bic = m * math.log(max((rss_r if rss_r is not None else 1e300) / m, 1e-300)) + PENAL * len(sup) * math.log(m)
                    cand.append((bic, tuple(sup), nn, ('L', id(L), implicito)))
                    if DEPURA and len(sup) <= 7: print('compl', implicito, len(L), round(bic, 1), [(L[i][0] if i < nn else 'y*' + dl[i - nn][0]) for i in sup])
                    cand_libs[('L', id(L), implicito)] = (Gl, L, dl)
                # tira o termo com menor t (o que menos explica)
                A = Gl[:, sup]
                gl = max(1, m - len(sup))
                try:
                    cov = np.linalg.pinv(A.T @ A) * max(rss / gl, 1e-300)
                    tt = np.abs(sol) / np.sqrt(np.maximum(np.diag(cov), 1e-300))
                except Exception:
                    tt = np.abs(sol) * gn[sup]
                if exato:
                    # sem ruído: a importância é o tamanho do termo
                    tt = np.abs(sol) * gn[sup]
                sup.pop(int(np.argmin(tt)))
                if exato and rss_v > (1e-6 * escala) ** 2 * m: break
        finally:
            lib, den_lib = lib_ant, den_ant
        return None

    cand_libs = {}
    nb_ = len(ib_s)
    yv_ = y[ic]
    peq = _pequenas(np.vstack([X[ib_s], X[ic]]), nomes)
    for implicito in (False, True):
        for L in peq:
            rr = completo(L, implicito, True)
            if rr:
                return dict(estado='OK', formula=rr[0], certeza='sei' if rr[1] else 'acho',
                            como='fração de somas (ajuste de todos os termos)' if implicito else 'soma de termos (ajuste de todos os termos)',
                            termos=rr[2], erro_nas_medidas_separadas=erro_max_sep(rr[0]), segundos=round(time.time() - t0, 2))
    # 1. soma simples
    rr = busca(F, yb, F.shape[1], True, t0 + 0.4 * tempo)
    if rr:
        return dict(estado='OK', formula=rr[0], certeza='sei' if rr[1] else 'acho', como='soma de termos',
                    termos=rr[2], erro_nas_medidas_separadas=erro_max_sep(rr[0]), segundos=round(time.time() - t0, 2))
    # 2. fração (forma multiplicada)
    G = np.column_stack([F, D]) if D.shape[1] else None
    if G is not None:
        rr = busca(G, yb, F.shape[1], True, t0 + 0.7 * tempo)
        if rr:
            return dict(estado='OK', formula=rr[0], certeza='sei' if rr[1] else 'acho', como='fração de somas',
                        termos=rr[2], erro_nas_medidas_separadas=erro_max_sep(rr[0]), segundos=round(time.time() - t0, 2))
    if ruido is False:
        return dict(estado='NAO_SEI', motivo='nenhuma soma exata')
    # 3. com ruído: melhor equilíbrio erro x tamanho
    # 3a. frações com ruído: denominador simples (1 + c·d) e TODAS as combinações pequenas de numerador nas
    #     bibliotecas pequenas (algébricas). A eliminação para trás e o feixe quase nunca guardam a coluna y·d com ruído.
    fim_3a = max(t0 + 0.6 * tempo, time.time() + 0.2 * tempo)   # tempo próprio: as buscas exatas podem ter gasto tudo
    for L in sorted(peq, key=len):
        if time.time() > fim_3a: break
        Fall = np.column_stack([v for _, v, _ in L])
        Fl = Fall[:nb_]
        nn = Fl.shape[1]
        dl = [m for m in L if 0 < m[2] <= 2 and '**(-' not in m[0]
              and not any(k in m[0] for k in ('sin', 'cos', 'exp', 'tanh', 'log', 'sqrt'))][:12]
        if not dl: continue
        Gl = np.column_stack([Fl] + [-yb * v[:nb_] for _, v, _ in dl])
        chave = ('L', id(L), 'frac')
        cand_libs[chave] = (Gl, L, dl)
        m = len(yb)
        dvals = [v[:nb_] for _, v, _ in dl]
        # 1º passo barato: erro da forma multiplicada pelas equações normais (sem montar previsões);
        # 2º passo: as melhores combinações recebem o erro de verdade (dividindo) e entram como candidatas.
        GG_ = Gl.T @ Gl; Gy_ = Gl.T @ yb; yy_ = float(yb @ yb)
        rapidos = []
        for kn in range(1, MAX_TERMOS_RUIDO):
            if math.comb(nn, kn) * len(dl) > 60000 or time.time() > fim_3a: break
            for kd in range(len(dl)):
                for comb in itertools.combinations(range(nn), kn):
                    sup = list(comb) + [nn + kd]
                    Gs2 = GG_[np.ix_(sup, sup)]
                    try:
                        c_ = np.linalg.solve(Gs2, Gy_[sup])
                    except np.linalg.LinAlgError:
                        continue
                    rss_i = yy_ - float(Gy_[sup] @ c_)
                    rapidos.append((m * math.log(max(rss_i / m, 1e-300)) + PENAL * len(sup) * math.log(m), sup, kd))
        rapidos.sort(key=lambda z: z[0])
        if DEPURA: print('3a', nn, len(rapidos), round(time.time() - t0, 2))
        # o erro da forma multiplicada pesa diferente para cada denominador e tamanho:
        # guarda as 5 melhores de cada (denominador, número de termos)
        por_d = {}
        escolhidos = [sup for _, sup, _ in rapidos] if len(rapidos) <= 6000 else []   # poucas: todas recebem o erro de verdade
        for b_, sup, kd in (rapidos if not escolhidos else []):
            ch_ = (kd, len(sup))
            if por_d.get(ch_, 0) < 5:
                por_d[ch_] = por_d.get(ch_, 0) + 1; escolhidos.append(sup)
        for sup in escolhidos:
            try:
                sol, rss = _ajusta(Gl, yb, sup)
            except Exception:
                continue
            rr_ = rss_real(Gl, nn, sup, sol, dvals)
            if rr_ is None: continue
            cand.append((m * math.log(max(rr_ / m, 1e-300)) + PENAL * len(sup) * math.log(m), tuple(sup), nn, chave))
    for implicito in (False, True):
        for L in peq:
            if time.time() < fim: completo(L, implicito, False)
    busca(F, yb, F.shape[1], False, fim)
    if G is not None and time.time() < fim:
        busca(G, yb, F.shape[1], False, fim)
    if not cand: return dict(estado='NAO_SEI', motivo='sem candidatos')
    cand.sort(key=lambda z: z[0])
    cand = [c for c in cand if len(c[1]) <= MAX_TERMOS_RUIDO]
    if DEPURA: print('cands', len(cand), round(time.time() - t0, 2))
    # as 400 melhores frações recebem o erro de verdade já com os números reajustados (Sanathanan–Koerner)
    novos_c = []
    for c in [c for c in cand if (c[3] is True or isinstance(c[3], tuple)) and c[2] < (cand_libs[c[3]][0].shape[1] if isinstance(c[3], tuple) else G.shape[1] if G is not None else 0)][:400]:
        bic, s2, n_num, usa_G = c
        GG = cand_libs[usa_G][0] if isinstance(usa_G, tuple) else G
        if not any(i >= n_num for i in s2): continue
        try:
            sol0, _ = _ajusta(GG, yb, list(s2))
            sk = _sk(GG, yb, list(s2), n_num, sol0)
        except Exception:
            sk = None
        if sk is None: continue
        m = len(yb)
        novos_c.append((m * math.log(max(sk[2] / m, 1e-300)) + PENAL * len(s2) * math.log(m), s2, n_num, usa_G))
    if DEPURA and novos_c: print('sk', sorted(novos_c, key=lambda z: z[0])[:3])
    if novos_c:
        cand = sorted(cand + novos_c, key=lambda z: z[0])
    for bic, s2, n_num, usa_G in cand[:8]:
        if isinstance(usa_G, tuple):
            GG, L_, dl_ = cand_libs[usa_G]
            lib_ant, den_ant = lib, den_lib
            lib, den_lib = L_, dl_
            try:
                out = tenta(GG, yb, list(s2), n_num, False)
            finally:
                lib, den_lib = lib_ant, den_ant
        else:
            GG = G if usa_G else F
            out = tenta(GG, yb, list(s2), n_num, False)
        if not out:
            if DEPURA: print('rej-tenta', round(bic, 1), s2)
            continue
        txt, rec, sol = out
        e_sep = erro_sep(txt)
        e_tr = math.sqrt(_ajusta(GG, yb, list(s2))[1] / len(yb))
        sb = sobra_abs(txt, X[ib], y[ib], avalia_txt)
        z = estrutura_abs(txt, X[ib], y[ib], avalia_txt)
        if DEPURA: print('top', round(bic, 1), txt[:110], 'esep', round(e_sep, 4), 'etr', round(e_tr, 4), 'sb', round(sb, 3), 'z', round(z, 2))
        if z > Z_ESTRUTURA: continue
        if DEPURA: print('cand', round(bic, 1), txt[:80], e_sep, e_tr, sb)
        if not (e_sep < 1.5 * e_tr + 1e-12): continue
        if e_sep > R2_MIN_FALTA * float(np.std(y[ic])): continue   # explica pouco do alvo: não é lei, é chute
        if sb > SOBRA_MAX: continue
        try:   # ruído estimado com a fórmula de verdade (em fração, o ajuste multiplicado exagera)
            e_tr_r = float(np.sqrt(np.mean((avalia_txt(txt, X[ib_s]) - yb) ** 2)))
        except Exception:
            e_tr_r = e_tr
        return dict(estado='OK', formula=txt, certeza='acho', como='soma de termos com ruído', termos=len(s2),
                    ruido_estimado=e_tr_r / escala, erro_nas_medidas_separadas=e_sep / escala, sobra=round(sb, 4),
                    constantes_reconhecidas=rec, segundos=round(time.time() - t0, 2))
    return dict(estado='NAO_SEI', motivo='nenhuma soma passou na conferência', segundos=round(time.time() - t0, 2))


def sobra_abs(txt, X, y, avalia):
    """R² fora da amostra de um polinômio (grau 2/3, ridge) ajustado aos erros. 0 = o erro é só ruído."""
    with np.errstate(all='ignore'):
        p = avalia(txt, X)
        rr = p - y
        if not np.all(np.isfinite(rr)): return 1.0
        rr = rr - rr.mean()
        if float(rr @ rr) == 0: return 0.0
        n = X.shape[1]
        Z = (X - X.mean(0)) / (X.std(0) + 1e-12)
        feats = [Z[:, i] for i in range(n)] + [Z[:, i] * Z[:, j] for i in range(n) for j in range(i, n)]
        if n <= 4: feats += [Z[:, i] * Z[:, j] * Z[:, l] for i in range(n) for j in range(i, n) for l in range(j, n)]
        Fz = np.column_stack(feats); Fz = (Fz - Fz.mean(0)) / (Fz.std(0) + 1e-12)
        M = len(rr); dobra = np.arange(M) % 5
        melhor = -1.0
        for lam in (1.0, 10.0, 100.0):
            sq = 0.0
            for d in range(5):
                tr = dobra != d; te = ~tr
                A = Fz[tr]; mu = rr[tr].mean()
                w = np.linalg.solve(A.T @ A + lam * np.eye(Fz.shape[1]), A.T @ (rr[tr] - mu))
                sq += float(np.sum((rr[te] - mu - Fz[te] @ w) ** 2))
            melhor = max(melhor, 1.0 - sq / float(rr @ rr))
    return melhor


def estrutura_abs(txt, X, y, avalia):
    """Os erros parecem só ruído? Ordena as medidas por cada grandeza, por produtos e razões de pares e pela previsão,
    e mede a autocorrelação dos erros vizinhos (z). Ruído puro dá z perto de 0; lei errada deixa padrão (z alto)."""
    with np.errstate(all='ignore'):
        p = avalia(txt, X)
        rr = p - y
        if not np.all(np.isfinite(rr)): return float('inf')
        rr = rr - rr.mean(); den = float(rr @ rr)
        if den == 0: return 0.0
        n = X.shape[1]
        chaves = [p] + [X[:, j] for j in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                chaves.append(X[:, i] * X[:, j])
                if np.all(X[:, j] != 0): chaves.append(X[:, i] / X[:, j])
        zmax = 0.0
        for ch in chaves:
            if not np.all(np.isfinite(ch)): continue
            o = np.argsort(ch, kind='stable'); q = rr[o]
            zmax = max(zmax, float(q[:-1] @ q[1:]) / den * math.sqrt(len(q)))
    return zmax
