# -*- coding: utf-8 -*-
"""Descoberta de leis a partir de medidas (números reais). Sem LLM, sem rede.

Entrada: medidas X (linhas = experimentos, colunas = grandezas), o alvo y e, se houver, as unidades de cada grandeza.
Saída: uma fórmula escrita com os nomes das grandezas, ou "não sei".

Como ela trabalha:
 1. Separa parte das medidas para conferir depois (ela não usa essas na busca).
 2. Análise dimensional (se há unidades): junta as grandezas em grupos sem unidade.
 3. Busca de baixo para cima (a mesma ideia da cientista: menor fórmula primeiro, sem repetir fórmulas que dão os mesmos
    números), agora com números reais. Para cada pedaço de fórmula e, testa de uma vez só:
       y = C · (produto de potências das grandezas) · e^p        (lei de potência com um miolo)
       y = C · (produto de potências das grandezas) · exp(p·e)
       y = a·e + b   (também depois de tirar as unidades do alvo)
 4. Arredonda expoentes para frações simples, reconhece a constante (fração, pi, raiz) e CONFERE nas medidas separadas.
    Só afirma se o erro relativo for menor que 1e-8 nas medidas que ela não usou.
"""
import itertools
import math
import time
from fractions import Fraction

import numpy as np

TOL_BUSCA = 1e-6
TOL_CONF = 1e-8
PESO_TAMANHO = 1.0     # medidas com ruído: cada unidade de tamanho da fórmula precisa "pagar" com erro menor (critério MDL)
DEPURA = False
SOBRA_MAX = 0.03       # fração do erro que ainda dá para prever pelas grandezas; acima disso ela não responde
Z_ESTRUTURA = 4.5      # se os erros da fórmula ainda mostram padrão acima disso, ela não responde
N_ASSIN = 32


# ------------------------------------------------------------------ constantes e frações
def _fracao(v, den=6, tol=1e-6):
    f = Fraction(v).limit_denominator(den)
    return f if abs(float(f) - v) <= tol * max(1.0, abs(v)) else None


def _txt_frac(f):
    return str(f.numerator) if f.denominator == 1 else f'({f.numerator}/{f.denominator})'


def reconhecer_constante(c):
    """c -> (texto, valor exato em float) com r·pi^k ou raiz disso; None se não reconhece."""
    if c == 0 or not math.isfinite(c): return None
    s = '-' if c < 0 else ''
    a = abs(c)
    melhor = None
    for raiz in (False, True):
        v = a * a if raiz else a
        for k in (0, 1, -1, 2, -2, 3, -3):
            r = v / math.pi ** k
            f = Fraction(r).limit_denominator(1000)
            if f.numerator == 0 or abs(float(f) - r) > 1e-9 * r: continue
            if max(f.numerator, f.denominator) > 720: continue
            custo = math.log(f.numerator * f.denominator + 1) + 2 * abs(k) + (3 if raiz else 0)
            t = _txt_frac(f)
            if k: t += f'*pi**({k})'
            if raiz: t = f'sqrt({t})'
            val = float(f) * math.pi ** k
            val = math.sqrt(val) if raiz else val
            if melhor is None or custo < melhor[0]:
                melhor = (custo, s + t, -val if c < 0 else val)
    return (melhor[1], melhor[2]) if melhor else None


def _fracao_simples(lo, hi, max_den=1000):
    """A fração de menor denominador dentro de [lo, hi] (lo > 0)."""
    for d in range(1, max_den + 1):
        nmin = math.ceil(lo * d - 1e-15)
        if nmin <= hi * d + 1e-15 and nmin > 0:
            return Fraction(nmin, d)
    return None


def reconhecer_constante_tol(c, tol):
    """Como reconhecer_constante, mas aceita a forma mais simples dentro de uma folga relativa tol (medidas com ruído)."""
    if c == 0 or not math.isfinite(c): return None
    tol = min(max(tol, 1e-9), 0.2)
    s = '-' if c < 0 else ''
    a = abs(c)
    melhor = None
    for raiz in (False, True):
        v = a * a if raiz else a
        for k in (0, 1, -1, 2, -2, 3, -3):
            r = v / math.pi ** k
            for parte in (1 / 6, 1 / 3, 2 / 3, 1.0):     # tol = 3 desvios; testa também folgas menores
                t = (2 * tol if raiz else tol) * parte
                fr = _fracao_simples(r * (1 - t), r * (1 + t), 720)
                if fr is None or max(fr.numerator, fr.denominator) > 720: continue
                val = float(fr) * math.pi ** k
                val = math.sqrt(val) if raiz else val
                z = 3 * abs(val / a - 1) / tol
                custo = math.log(fr.numerator * fr.denominator + 1) + 2 * abs(k) + (3 if raiz else 0) + 0.5 * z * z
                tx = _txt_frac(fr)
                if k: tx += f'*pi**({k})'
                if raiz: tx = f'sqrt({tx})'
                if melhor is None or custo < melhor[0] - 1e-12:
                    melhor = (custo, s + tx, -val if c < 0 else val)
    return (melhor[1], melhor[2]) if melhor else None


def _exp_simples(v, folga, den=6):
    """Fração simples (denominador até den) dentro de v ± folga; a de menor denominador."""
    for d in range(1, den + 1):
        k = round(v * d)
        if abs(k / d - v) <= folga: return Fraction(k, d)
    return None


def _complexidade(corpo):
    """Tamanho de uma fórmula sem a constante da frente: grandezas, funções e números contam 1; expoentes que não são 1
    custam um pouco mais; número com vírgula (constante ajustada, não reconhecida) custa 3."""
    import re
    c = 0.0
    for m in re.finditer(r'\*\*\(?(-?\d+)(?:/(\d+))?\)?', corpo):
        num, den = abs(int(m[1])), int(m[2] or 1)
        c += 0.5 * (num - 1) + 0.5 * (den - 1) + (0.5 if m[1].startswith('-') else 0)
    resto = re.sub(r'\*\*\(?-?\d+(?:/\d+)?\)?', '', corpo)
    for t in re.findall(r'[A-Za-z_]\w*|\d+\.\d+(?:e[-+]?\d+)?|\d+', resto):
        c += 3 if ('.' in t and t[0].isdigit()) else 1
    return c


def _custo_const(txt):
    """Custo de uma constante reconhecida (texto de reconhecer_constante_tol): 1 custa 0, 1/2 pouco, 38/157 muito."""
    import re
    ns = [int(x) for x in re.findall(r'\d+', re.sub(r'pi\*\*\(-?\d\)', '', txt))]
    p = 1
    for x in ns: p *= x
    return (math.log(p) + (2 if 'pi' in txt else 0) + (2 if 'sqrt' in txt else 0)) / 1.5


# ------------------------------------------------------------------ análise dimensional
def grupos_sem_unidade(U):
    """U: n×k (unidades de cada grandeza). Devolve vetores inteiros v com U^T v = 0 (base reduzida)."""
    import sympy
    n = len(U)
    M = sympy.Matrix([[sympy.Rational(x).limit_denominator(12) for x in linha] for linha in U]).T
    base = []
    for v in M.nullspace():
        den = sympy.ilcm(*[sympy.Rational(x).q for x in v])
        w = [int(x * den) for x in v]
        g = 0
        for x in w: g = math.gcd(g, abs(x))
        base.append([x // g for x in w] if g else w)
    # reduz: troca um vetor por soma/diferença com outro quando fica mais simples
    mudou = True
    norma = lambda v: sum(abs(x) for x in v) + 0.1 * sum(1 for x in v if x)
    while mudou:
        mudou = False
        for i in range(len(base)):
            for j in range(len(base)):
                if i == j: continue
                for s in (1, -1):
                    w = [a + s * b for a, b in zip(base[i], base[j])]
                    if any(w) and norma(w) < norma(base[i]):
                        base[i] = w; mudou = True
    out = []
    for v in base:
        if sum(1 for x in v if x > 0) < sum(1 for x in v if x < 0) or (v and next(x for x in v if x) < 0 and sum(v) <= 0):
            v = [-x for x in v]
        out.append(v)
    return out


def solucao_particular(U, alvo):
    """Expoentes racionais p com U^T p = alvo (ou None)."""
    A = np.array(U, float).T
    b = np.array(alvo, float)
    if not np.any(b): return [Fraction(0)] * len(U)
    p, *_ = np.linalg.lstsq(A, b, rcond=None)
    if np.max(np.abs(A @ p - b)) > 1e-9: return None
    fr = [_fracao(float(x), den=12, tol=1e-9) for x in p]
    return fr if all(f is not None for f in fr) else None


def _txt_monomio(nomes, exps):
    ps = []
    for n, e in zip(nomes, exps):
        if e == 0: continue
        ps.append(n if e == 1 else f'{n}**{_txt_frac(e) if e > 0 else "(" + str(e.numerator) + ("/" + str(e.denominator) if e.denominator != 1 else "") + ")"}')
    return '*'.join(ps) if ps else '1'


# ------------------------------------------------------------------ busca
UN = [('neg', lambda a: -a, '(-{})'), ('inv', lambda a: 1.0 / a, '(1/{})'), ('sq', lambda a: a * a, '({})**2'),
      ('sqrt', np.sqrt, 'sqrt({})'), ('exp', np.exp, 'exp({})'), ('log', np.log, 'log({})'), ('sin', np.sin, 'sin({})'),
      ('cos', np.cos, 'cos({})'), ('tanh', np.tanh, 'tanh({})'), ('arcsin', np.arcsin, 'arcsin({})')]
BIN = [('add', np.add, '({}+{})', True), ('sub', np.subtract, '({}-{})', False), ('mul', np.multiply, '({}*{})', True),
       ('div', np.divide, '({}/{})', False)]
AMB = {k: getattr(np, k) for k in 'sqrt exp log sin cos tanh arcsin pi'.split()}


class _Banco:
    def __init__(self):
        self.vals = {}      # tam -> matriz N×R
        self.exprs = {}     # tam -> lista de textos
        self.vistos = {}    # hash da assinatura -> índice em self.todos
        self.todos = []
        self.sem_const = False

    def chaves(self, V):
        m, e = np.frexp(V)
        k = np.round(m * (1 << 24)).astype(np.int64) * 4096 + e
        return k

    def novos(self, V, textos):
        """Filtra finitos, não repetidos. V: N×R; textos: função índice->texto."""
        ok = np.all(np.isfinite(V), axis=1) & (np.max(np.abs(V), axis=1) < 1e12) & (np.max(np.abs(V), axis=1) > 1e-12)
        if self.sem_const: ok &= (np.ptp(V, axis=1) > 0)
        idx = np.nonzero(ok)[0]
        if not len(idx): return np.zeros((0, V.shape[1])), []
        K = self.chaves(V[idx])
        fica = []
        base = len(self.todos)
        for j, i in enumerate(idx):
            b = hash(K[j].tobytes())
            if b in self.vistos: continue
            self.vistos[b] = base + len(fica); fica.append(i)
        T = [textos(i) for i in fica]
        self.todos.extend(T)
        return V[fica], T

    def procura(self, Z):
        """Para cada linha de Z, o texto de uma fórmula já vista com os mesmos números (ou None)."""
        ok = np.all(np.isfinite(Z), axis=1)
        K = self.chaves(np.where(np.isfinite(Z), Z, 1.0))
        out = []
        for j in range(len(Z)):
            if not ok[j]: continue
            i = self.vistos.get(hash(K[j].tobytes()))
            if i is not None: out.append((j, self.todos[i]))
        return out


def _descobrir_principal(X, y, nomes, unidades=None, unidade_alvo=None, tempo=100.0, max_cand=2_500_000, semente=0):
    """Busca principal (produtos, potências, funções). Devolve dict(estado='OK'|'NAO_SEI', formula=texto, como=..., ...)."""
    t0 = time.time()
    X = np.asarray(X, float); y = np.asarray(y, float)
    n = X.shape[1]
    r = np.random.default_rng(semente)
    perm = r.permutation(len(y))
    n_conf = max(20, len(y) // 3) if len(y) >= 60 else max(2, len(y) // 4)
    conf, busca = perm[:n_conf], perm[n_conf:]
    Xb, yb, Xc, yc = X[busca], y[busca], X[conf], y[conf]
    if np.any(yb == 0) or np.ptp(yb) == 0:
        return dict(estado='NAO_SEI', motivo='alvo constante ou com zeros')
    R = min(N_ASSIN, len(busca))
    Xr, yr = Xb[:R], yb[:R]
    positivos = [j for j in range(n) if np.all(X[:, j] > 0)]

    def env(Xm):
        d = dict(AMB)
        for j, nm in enumerate(nomes): d[nm] = Xm[:, j]
        return d

    def conferir(formula):
        try:
            with np.errstate(all='ignore'):
                p = eval(formula, {'__builtins__': {}}, env(Xc)) * np.ones(len(yc))
                pb = eval(formula, {'__builtins__': {}}, env(Xb)) * np.ones(len(yb))
        except Exception:
            return None
        if not (np.all(np.isfinite(p)) and np.all(np.isfinite(pb))): return None
        return max(float(np.max(np.abs(p - yc) / np.abs(yc))), float(np.max(np.abs(pb - yb) / np.abs(yb))))

    # regressoras de potência: 1 e log de cada grandeza positiva
    def proj(Xm):
        A = np.column_stack([np.ones(len(Xm))] + [np.log(Xm[:, j]) for j in positivos])
        Q, _ = np.linalg.qr(A)
        return A, Q
    Ar, Qr = proj(Xr)
    ly = np.log(np.abs(yr))
    ly_res = ly - Qr @ (Qr.T @ ly)

    def fecha(tipo, e_txt):
        """Ajusta nas medidas de busca, arredonda, reconhece a constante e confere. Devolve dict ou None."""
        with np.errstate(all='ignore'):
            try:
                e = (eval(e_txt, {'__builtins__': {}}, env(Xb)) * np.ones(len(yb))) if e_txt else None
            except Exception:
                return None
        if tipo in ('pot', 'pot_e', 'exp_e'):
            cols = [np.ones(len(yb))] + [np.log(Xb[:, j]) for j in positivos]
            if tipo == 'pot_e':
                if np.any(e == 0) or not np.all(np.isfinite(e)): return None
                cols.append(np.log(np.abs(e)))
            if tipo == 'exp_e':
                if not np.all(np.isfinite(e)): return None
                cols.append(e)
            A = np.column_stack(cols)
            sol, *_ = np.linalg.lstsq(A, np.log(np.abs(yb)), rcond=None)
            exps = [_fracao(float(v)) for v in sol[1:]]
            if any(f is None for f in exps): return None
            if tipo != 'pot' and exps[-1] == 0: return None
            # refaz só a constante, com os expoentes exatos
            fixo = sum(float(f) * A[:, i + 1] for i, f in enumerate(exps))
            c = float(np.exp(np.mean(np.log(np.abs(yb)) - fixo)))
            ex_m = [Fraction(0)] * n
            for j, f in zip(positivos, exps): ex_m[j] = f
            mono = _txt_monomio(nomes, ex_m)
            if tipo == 'pot':
                miolo = ''
            elif tipo == 'pot_e':
                p = exps[-1]
                if p.denominator != 1 and np.any(e < 0): return None
                miolo = f'*({e_txt})' if p == 1 else f'*({e_txt})**({p.numerator}/{p.denominator})' if p.denominator != 1 else f'*({e_txt})**({p.numerator})'
            else:
                p = exps[-1]
                miolo = f'*exp({_txt_frac(p) if p > 0 else "(" + str(float(p)) + ")"}*({e_txt}))' if p != 1 else f'*exp({e_txt})'
                if p < 0: miolo = f'*exp(({p.numerator}/{p.denominator})*({e_txt}))'
            # sinal: testa + e -
            for sinal in (1, -1):
                rc = reconhecer_constante(sinal * c)
                ctxt = rc[0] if rc else repr(sinal * c)
                f = f'{ctxt}*{mono}{miolo}'
                err = conferir(f)
                if err is not None and err < TOL_CONF:
                    return dict(formula=f, erro_conferencia=err, constante_reconhecida=bool(rc))
            return None
        if tipo in ('lin', 'lin_dim'):
            base = yb / mono_dim_b if tipo == 'lin_dim' else yb
            A = np.column_stack([e, np.ones(len(yb))])
            sol, *_ = np.linalg.lstsq(A, base, rcond=None)
            a, b = float(sol[0]), float(sol[1])
            if abs(b) < 1e-9 * max(1.0, float(np.max(np.abs(base)))): b = 0.0
            ra = reconhecer_constante(a); rb = reconhecer_constante(b) if b else ('0', 0.0)
            at = ra[0] if ra else repr(a); bt = rb[0] if rb else repr(b)
            f = f'({at}*({e_txt})' + (f'+{bt})' if b else ')')
            if tipo == 'lin_dim': f = f'{mono_dim_txt}*{f}'
            err = conferir(f)
            if err is not None and err < TOL_CONF:
                return dict(formula=f, erro_conferencia=err, constante_reconhecida=bool(ra and rb))
        return None

    # ---------------- medidas com ruído: guarda as melhores fórmulas aproximadas enquanto a busca exata anda
    cand_r = []            # dict(formula, nota, compl, como)
    melhor_r = [float('inf')]
    n_fech = [0]
    N_b = len(yb)
    lyb = np.log(np.abs(yb))

    def nota_rel(formula, Xm, ym):
        try:
            with np.errstate(all='ignore'):
                p = eval(formula, {'__builtins__': {}}, env(Xm)) * np.ones(len(ym))
        except Exception:
            return None
        if not np.all(np.isfinite(p)): return None
        with np.errstate(all='ignore'):
            q = p / ym
            d = np.where(q > 0, np.log(np.where(q > 0, q, 1.0)), 1.0 + np.abs(q))
        return float(np.sqrt(np.mean(d * d)))

    def registra(formula, como):
        s_ = nota_rel(formula, Xb, yb)
        if s_ is None: return
        cand_r.append(dict(formula=formula, nota=s_, compl=_complexidade(formula), como=como, exata=True))
        if s_ < melhor_r[0]: melhor_r[0] = s_

    def pot_seq(alvo_log, cols):
        """Ajusta alvo_log = c + soma(exp_i * cols_i), fixando um expoente de cada vez (o mais certo primeiro) numa
        fração simples compatível com a incerteza. Devolve a lista de frações ou None."""
        k = len(cols)
        fixos = [None] * k
        resto = alvo_log.copy()
        while True:
            livres = [i for i in range(k) if fixos[i] is None]
            if not livres: break
            A = np.column_stack([np.ones(len(resto))] + [cols[i] for i in livres])
            try:
                sol, *_ = np.linalg.lstsq(A, resto, rcond=None)
                res = resto - A @ sol
                gl = max(1, len(resto) - A.shape[1])
                cov = np.linalg.pinv(A.T @ A) * float(res @ res) / gl
            except Exception:
                return None
            se = np.sqrt(np.maximum(np.diag(cov)[1:], 0))
            j = int(np.argmin(se))
            fr = _exp_simples(float(sol[1 + j]), 3 * float(se[j]) + 1e-7)
            if fr is None or abs(fr) > 6: return None
            fixos[livres[j]] = fr
            resto = resto - float(fr) * cols[livres[j]]
        return fixos

    def com_constante(corpo, como):
        """corpo: fórmula sem a constante da frente. Ajusta a constante, tenta reconhecer e registra."""
        try:
            with np.errstate(all='ignore'):
                val = eval(corpo, {'__builtins__': {}}, env(Xb)) * np.ones(N_b)
        except Exception:
            return
        if not np.all(np.isfinite(val)) or np.any(val == 0): return
        q = yb / val
        if np.ptp(np.sign(q)) != 0: return
        lq = np.log(np.abs(q))
        c = float(np.sign(q[0]) * np.exp(lq.mean()))
        se = float(lq.std()) / math.sqrt(N_b)
        f_num = f'{c!r}*{corpo}'
        s_num = nota_rel(f_num, Xb, yb)
        if s_num is None: return
        rc = reconhecer_constante_tol(c, 3 * se)
        if rc:
            f_rec = f'{rc[0]}*{corpo}'
            s_rec = nota_rel(f_rec, Xb, yb)
            if s_rec is not None and s_rec <= s_num * 1.02 + 1e-12:
                cand_r.append(dict(formula=f_rec, nota=s_rec, compl=_complexidade(corpo) + _custo_const(rc[0]), como=como, exata=True))
                if s_rec < melhor_r[0]: melhor_r[0] = s_rec
                return
        cand_r.append(dict(formula=f_num, nota=s_num, compl=_complexidade(corpo) + 4, como=como, exata=False))
        if s_num < melhor_r[0]: melhor_r[0] = s_num

    def fecha_ruido(tipo, e_txt):
        n_fech[0] += 1
        with np.errstate(all='ignore'):
            try:
                e = (eval(e_txt, {'__builtins__': {}}, env(Xb)) * np.ones(N_b)) if e_txt else None
            except Exception:
                return
            if e is not None and not np.all(np.isfinite(e)): return
            if tipo in ('pot', 'pot_e', 'exp_e'):
                cols = [np.log(Xb[:, j]) for j in positivos]
                if tipo == 'pot_e':
                    if np.any(e == 0): return
                    cols.append(np.log(np.abs(e)))
                if tipo == 'exp_e': cols.append(e)
                exps = pot_seq(lyb, cols)
                if exps is None: return
                if tipo != 'pot' and exps[-1] == 0: return
                ex_m = [Fraction(0)] * n
                for j, fr in zip(positivos, exps): ex_m[j] = fr
                mono = _txt_monomio(nomes, ex_m)
                if tipo == 'pot': corpo = mono
                elif tipo == 'pot_e':
                    p = exps[-1]
                    if p.denominator != 1 and np.any(e < 0): return
                    corpo = f'{mono}*({e_txt})**({p.numerator}/{p.denominator})' if p != 1 else f'{mono}*({e_txt})'
                else:
                    p = exps[-1]
                    corpo = f'{mono}*exp(({p.numerator}/{p.denominator})*({e_txt}))' if p != 1 else f'{mono}*exp({e_txt})'
                com_constante(corpo, tipo)
                return
            if tipo in ('lin', 'lin_dim'):
                base = yb / mono_dim_b if tipo == 'lin_dim' else yb
                peso = 1.0 / base
                try:
                    for _ in range(3):      # pesos pela previsão (não pelo alvo com ruído), para não puxar as constantes
                        A = np.column_stack([e * peso, peso]); alvo_p = base * peso
                        sol, *_ = np.linalg.lstsq(A, alvo_p, rcond=None)
                        pred = sol[0] * e + sol[1]
                        if np.any(pred == 0) or np.ptp(np.sign(pred * base)) != 0 or np.any(pred * base < 0): break
                        peso = 1.0 / pred
                    res = alvo_p - A @ sol
                    cov = np.linalg.pinv(A.T @ A) * float(res @ res) / max(1, N_b - 2)
                except Exception:
                    return
                a, b = float(sol[0]), float(sol[1])
                sa, sb = math.sqrt(max(cov[0, 0], 0)), math.sqrt(max(cov[1, 1], 0))
                if a == 0: return
                if abs(b) < 3 * sb + 1e-12:
                    b = 0.0
                    u = A[:, 0]
                    a = float((u @ alvo_p) / (u @ u)); sa = math.sqrt(float(np.sum((alvo_p - a * u) ** 2)) / max(1, N_b - 1) / float(u @ u))
                ra = reconhecer_constante_tol(a, 3 * sa / abs(a))
                rb = reconhecer_constante_tol(b, 3 * sb / abs(b)) if b else ('0', 0.0)
                pre = f'{mono_dim_txt}*' if tipo == 'lin_dim' else ''
                c_dim = _complexidade(mono_dim_txt) if tipo == 'lin_dim' else 0
                f_num = pre + f'({a!r}*({e_txt})' + (f'+{b!r})' if b else ')')
                s_num = nota_rel(f_num, Xb, yb)
                if s_num is None: return
                if ra and rb:
                    f_rec = pre + f'({ra[0]}*({e_txt})' + (f'+{rb[0]})' if b else ')')
                    s_rec = nota_rel(f_rec, Xb, yb)
                    if s_rec is not None and s_rec <= s_num * 1.02 + 1e-12:
                        cand_r.append(dict(formula=f_rec, nota=s_rec, como=tipo, exata=True,
                                           compl=_complexidade(e_txt) + c_dim + _custo_const(ra[0]) + (1 + _custo_const(rb[0]) if b else 0)))
                        if s_rec < melhor_r[0]: melhor_r[0] = s_rec
                        return
                cand_r.append(dict(formula=f_num, nota=s_num, como=tipo, exata=False, compl=_complexidade(e_txt) + c_dim + 4 + (4 if b else 0)))
                if s_num < melhor_r[0]: melhor_r[0] = s_num

    def estrutura(formula):
        """Os erros da fórmula parecem só ruído? Devolve o maior z de autocorrelação dos erros, ordenando as medidas
        por cada grandeza, por produtos e razões de pares e pela própria previsão. z alto = sobrou padrão."""
        with np.errstate(all='ignore'):
            p = eval(formula, {'__builtins__': {}}, env(X)) * np.ones(len(y))
            rr = (p - y) / y
            if not np.all(np.isfinite(rr)): return float('inf')
            rr = rr - rr.mean(); den = float(rr @ rr)
            if den == 0: return 0.0
            chaves = [p] + [X[:, j] for j in range(n)]
            for i in range(n):
                for j in range(i + 1, n):
                    chaves.append(X[:, i] * X[:, j]); chaves.append(X[:, i] / X[:, j])
            zmax = 0.0
            for ch in chaves:
                if not np.all(np.isfinite(ch)): continue
                o = np.argsort(ch, kind='stable'); q = rr[o]
                rho = float(q[:-1] @ q[1:]) / den
                zmax = max(zmax, rho * math.sqrt(len(q)))
        return zmax

    def sobra(formula):
        """Quanto do erro da fórmula ainda dá para prever a partir das grandezas (0 = nada, o erro é só ruído).
        Ajusta um polinômio (grau 2 ou 3) aos erros, com validação cruzada, e devolve o R² fora da amostra."""
        with np.errstate(all='ignore'):
            p = eval(formula, {'__builtins__': {}}, env(X)) * np.ones(len(y))
            q = p / y
            if not np.all(np.isfinite(q)) or np.any(q <= 0): return 1.0
            rr = np.log(q); rr = rr - rr.mean()
            if float(rr @ rr) == 0: return 0.0
            cols = []
            for j in range(n):
                c = np.log(X[:, j]) if j in positivos else X[:, j]
                sd = c.std()
                if sd > 0: cols.append((c - c.mean()) / sd)
            if not cols: return 0.0
            Z = np.column_stack(cols); k = Z.shape[1]
            feats = [Z[:, i] for i in range(k)] + [Z[:, i] * Z[:, j] for i in range(k) for j in range(i, k)]
            if k <= 4: feats += [Z[:, i] * Z[:, j] * Z[:, l] for i in range(k) for j in range(i, k) for l in range(j, k)]
            F = np.column_stack(feats); F = (F - F.mean(0)) / (F.std(0) + 1e-12)
            N = len(rr); dobra = np.arange(N) % 5
            melhor = -1.0
            for lam in (1.0, 10.0, 100.0):
                sq = 0.0
                for d in range(5):
                    tr = dobra != d; te = ~tr
                    A = F[tr]; mu = rr[tr].mean()
                    w = np.linalg.solve(A.T @ A + lam * np.eye(F.shape[1]), A.T @ (rr[tr] - mu))
                    sq += float(np.sum((rr[te] - mu - F[te] @ w) ** 2))
                melhor = max(melhor, 1.0 - sq / float(rr @ rr))
        return melhor

    def resposta_ruido(ncand):
        """Escolhe, entre as aproximadas guardadas, a mais simples que erra tão pouco quanto a melhor."""
        if not cand_r: return None
        smin = min(c['nota'] for c in cand_r)
        if not (smin < 0.5): return None
        Nn_ = len(yb)
        mdl = lambda c: Nn_ * math.log(max(c['nota'], 1e-12) ** 2) + PESO_TAMANHO * c['compl'] * math.log(Nn_)
        bons = sorted(cand_r, key=mdl)
        for c in bons[:5]:
            sc = nota_rel(c['formula'], Xc, yc)
            if sc is None or sc > 1.5 * c['nota'] + 1e-12: continue
            z = estrutura(c['formula'])
            sb_ = sobra(c['formula']) if len(y) >= 100 else 0.0   # com poucas medidas não dá para julgar
            if DEPURA: print(c['formula'], c['nota'], sc, z, sb_)
            if z > Z_ESTRUTURA or sb_ > SOBRA_MAX: continue
            return dict(estado='OK', formula=c['formula'], como='medidas com ruído: ' + COMO.get(c['como'], c['como']), certeza='acho',
                        ruido_estimado=c['nota'], erro_nas_medidas_separadas=sc, z_estrutura=round(z, 2), sobra=round(sb_, 4),
                        constantes_reconhecidas=bool(c.get('exata')), candidatos=ncand, aproximadas_guardadas=len(cand_r),
                        segundos=round(time.time() - t0, 2))
        return None

    def resposta(d, como, ncand):
        return dict(estado='OK', formula=d['formula'], como=como, certeza='sei' if d['constante_reconhecida'] else 'acho',
                    erro_nas_medidas_separadas=d['erro_conferencia'], candidatos=ncand, segundos=round(time.time() - t0, 2))

    # 1. lei de potência pura
    if np.max(np.abs(ly_res)) < TOL_BUSCA * 10:
        d = fecha('pot', None)
        if d: return resposta(d, 'lei de potência (ajuste exato nos logaritmos)', 0)

    if positivos: fecha_ruido('pot', None)

    # 2. análise dimensional
    folhas = []          # (texto, valores em Xr)
    mono_dim_b = None; mono_dim_txt = None; mono_dim_r = None
    tem_unid = unidades is not None and any(any(u) for u in unidades)
    if tem_unid:
        try:
            G = grupos_sem_unidade(unidades)
        except Exception:
            G = None
        if G is None: tem_unid = False
        else:
            for v in G:
                if any(v[j] and j not in positivos for j in range(n)) and sum(1 for x in v if x) > 1:
                    pass
                t = _txt_monomio(nomes, [Fraction(x) for x in v])
                with np.errstate(all='ignore'):
                    val = np.prod([Xr[:, j] ** v[j] for j in range(n) if v[j]], axis=0) if any(v) else None
                if val is not None: folhas.append((f'({t})', val))
            pp = solucao_particular(unidades, unidade_alvo or [0] * len(unidades[0]))
            if pp is not None and any(pp):
                mono_dim_txt = '(' + _txt_monomio(nomes, pp) + ')'
                with np.errstate(all='ignore'):
                    mono_dim_b = np.prod([Xb[:, j] ** float(pp[j]) for j in range(n)], axis=0)
                    mono_dim_r = np.prod([Xr[:, j] ** float(pp[j]) for j in range(n)], axis=0)
    if not tem_unid:
        folhas = [(nomes[j], Xr[:, j]) for j in range(n)]
    yc_r = yr - yr.mean()
    yd = (yr / mono_dim_r) if mono_dim_r is not None else None
    yd_c = (yd - yd.mean()) if yd is not None else None
    gl_pot = max(1, R - 2 - len(positivos))

    def testar(V, T):
        """Testes em lote. Devolve a primeira resposta conferida ou None."""
        if not len(T): return None
        achados = []
        triagem = []
        with np.errstate(all='ignore'):
            # linear: y = a e + b
            for tipo, alvo_c in (('lin', yc_r), ('lin_dim', yd_c)):
                if alvo_c is None: continue
                Ec = V - V.mean(axis=1, keepdims=True)
                ee = np.einsum('ij,ij->i', Ec, Ec)
                a = (Ec @ alvo_c) / np.where(ee > 0, ee, np.nan)
                res = np.max(np.abs(alvo_c[None, :] - a[:, None] * Ec), axis=1) / (np.max(np.abs(alvo_c)) + 1e-300)
                for i in np.nonzero(res < TOL_BUSCA)[0]: achados.append((tipo, int(i)))
                alvo_o = yr if tipo == 'lin' else yd
                rel = (alvo_c[None, :] - a[:, None] * Ec) / alvo_o[None, :]
                sc = np.sqrt(np.einsum('ij,ij->i', rel, rel) / max(1, R - 2))
                triagem.append((tipo, sc))
            # potência com miolo e exponencial com miolo
            for tipo, M in (('pot_e', np.log(np.abs(V))), ('exp_e', V)):
                Mr = M - (M @ Qr) @ Qr.T
                ee = np.einsum('ij,ij->i', Mr, Mr)
                nm = np.einsum('ij,ij->i', M, M)
                p = (Mr @ ly_res) / np.where(ee > 1e-10 * (nm + 1e-300), ee, np.nan)
                Rm = ly_res[None, :] - p[:, None] * Mr
                res = np.max(np.abs(Rm), axis=1)
                for i in np.nonzero((res < TOL_BUSCA) & np.isfinite(p) & (np.abs(p) > 0.1))[0]: achados.append((tipo, int(i)))
                sc = np.sqrt(np.einsum('ij,ij->i', Rm, Rm) / gl_pot)
                sc[~(np.isfinite(p) & (np.abs(p) > 0.1))] = np.inf
                triagem.append((tipo, sc))
        for tipo, i in achados[:40]:
            d = fecha(tipo, T[i])
            if d: return d, tipo
        for tipo, sc in triagem:
            sc = np.where(np.isfinite(sc), sc, np.inf)
            lim = 1.3 * melhor_r[0]
            if len(sc) > 2:
                idx = np.argpartition(sc, 2)[:2]
            else:
                idx = np.arange(len(sc))
            for i in idx:
                if sc[i] < lim: fecha_ruido(tipo, T[int(i)])
        return None

    COMO = dict(pot='lei de potência', lin='y = a·e + b', lin_dim='y = unidades · (a·e + b)', pot_e='potências · miolo^p', exp_e='potências · exp(p·miolo)', meio='duas fórmulas que se encontram no meio')

    # alvo transformado: g(y) - b é lei de potência pura?  (ex.: y² - 1 = 2·...)
    for gt, g, ginv in (('{}**2', lambda v: v * v, 'sqrt({})'), ('1/{}', lambda v: 1.0 / v, '1/({})'), ('1/{}**2', lambda v: 1.0 / (v * v), '1/sqrt({})')):
        for bconst in (1.0, -1.0):
            with np.errstate(all='ignore'):
                z = g(yr) - bconst
                if np.any(z == 0) or not np.all(np.isfinite(z)) or np.ptp(np.sign(z)) != 0: continue
                lz = np.log(np.abs(z)); lres = lz - Qr @ (Qr.T @ lz)
            if np.max(np.abs(lres)) > TOL_BUSCA * 10: continue
            zb = g(yb) - bconst
            A = np.column_stack([np.ones(len(yb))] + [np.log(Xb[:, j]) for j in positivos])
            sol, *_ = np.linalg.lstsq(A, np.log(np.abs(zb)), rcond=None)
            exps = [_fracao(float(v)) for v in sol[1:]]
            if any(f is None for f in exps): continue
            fixo = sum(float(f) * A[:, i + 1] for i, f in enumerate(exps))
            cc = float(np.exp(np.mean(np.log(np.abs(zb)) - fixo))) * float(np.sign(zb[0]))
            ex_m = [Fraction(0)] * n
            for j, f in zip(positivos, exps): ex_m[j] = f
            rc = reconhecer_constante(cc)
            dentro = f'({rc[0] if rc else repr(cc)}*{_txt_monomio(nomes, ex_m)}+{bconst!r})'
            for sinal in ('', '-'):
                f = sinal + ginv.format(dentro)
                err = conferir(f)
                if err is not None and err < TOL_CONF:
                    return resposta(dict(formula=f, erro_conferencia=err, constante_reconhecida=bool(rc)), 'alvo transformado vira lei de potência', 0)

    # encontro no meio: o alvo (ou o quadrado dele, com ou sem as unidades) é soma, diferença, produto ou razão de
    # duas fórmulas que ela já montou?
    alvos = [(yr, '{}', False)]
    with np.errstate(all='ignore'):
        alvos.append((yr * yr, 'sqrt({})', True))

    def encontro(B, V, T):
        with np.errstate(all='ignore'):
            for z, fmt, dois in alvos:
                for Z, comb in ((z[None, :] - V, '({a}+{b})'), (z[None, :] + V, '({b}-{a})'), (z[None, :] / V, '({a}*{b})'),
                                (V / z[None, :], '({a}/{b})')):
                    for j, tb in B.procura(Z)[:20]:
                        E = comb.format(a=T[j], b=tb)
                        for sinal in (('', '-') if dois else ('',)):
                            f = sinal + fmt.format(E)
                            err = conferir(f)
                            if err is not None and err < TOL_CONF:
                                return dict(formula=f, erro_conferencia=err, constante_reconhecida=True), 'meio'
        return None

    total = [0]; ult_tam = [1]
    ALG = [u for u in UN if u[0] in ('neg', 'inv', 'sq', 'sqrt')]

    def busca(un_ops, consts, fim, rotulo, folhas=folhas, meio=False):
        B = _Banco()
        V1 = np.array([v for _, v in folhas] + [np.full(R, c) for _, c in consts])
        T1 = [t for t, _ in folhas] + [t for t, _ in consts]
        B.vals[1] = V1; B.exprs[1] = T1
        for row, tx in zip(B.chaves(V1), T1):
            B.vistos[hash(row.tobytes())] = len(B.todos); B.todos.append(tx)
        ncand = len(T1)
        r1 = testar(V1[:len(folhas)], T1[:len(folhas)])
        if r1: return resposta(r1[0], COMO[r1[1]] + ' — ' + rotulo, ncand)
        tam = 1
        cheio = False
        while time.time() < fim and not cheio:
            tam += 1
            B.sem_const = tam > 3
            Vs, Ts = [], []
            nlev = 0
            def guarda(Vn, Tn):
                nonlocal nlev, cheio
                Vs.append(Vn); Ts.extend(Tn); nlev += len(Tn)
                if ncand + nlev >= max_cand: cheio = True
                return testar(Vn, Tn) or (encontro(B, Vn, Tn) if meio else None)
            # unárias
            if tam - 1 in B.vals:
                A, TA = B.vals[tam - 1], B.exprs[tam - 1]
                for nome, f, fmt in un_ops:
                    if time.time() > fim or cheio: break
                    for i0 in range(0, len(TA), 100_000):
                        if time.time() > fim or cheio: break
                        with np.errstate(all='ignore'):
                            V = f(A[i0:i0 + 100_000])
                        Vn, Tn = B.novos(V, lambda i, fmt=fmt, i0=i0: fmt.format(TA[i0 + i]))
                        if len(Tn):
                            rr = guarda(Vn, Tn)
                            if rr: return resposta(rr[0], COMO[rr[1]] + ' — ' + rotulo, total[0] + ncand + nlev)
            # binárias
            for t1 in range(1, tam - 1):
                t2 = tam - 1 - t1
                if t1 not in B.vals or t2 not in B.vals: continue
                A, TA, Bv, TB = B.vals[t1], B.exprs[t1], B.vals[t2], B.exprs[t2]
                nb = len(TB)
                for nome, f, fmt, sim in BIN:
                    if sim and t1 > t2: continue
                    passo = max(1, 100_000 // max(1, nb))
                    for i0 in range(0, len(TA), passo):
                        if time.time() > fim or cheio: break
                        with np.errstate(all='ignore'):
                            V = f(A[i0:i0 + passo, None, :], Bv[None, :, :]).reshape(-1, R)
                        Vn, Tn = B.novos(V, lambda k, fmt=fmt, i0=i0, nb=nb: fmt.format(TA[i0 + k // nb], TB[k % nb]))
                        if len(Tn):
                            rr = guarda(Vn, Tn)
                            if rr: return resposta(rr[0], COMO[rr[1]] + ' — ' + rotulo, total[0] + ncand + nlev)
            if not Ts:
                if tam > 12: break
                continue
            B.vals[tam] = np.vstack(Vs); B.exprs[tam] = Ts
            ncand += len(Ts)
        total[0] += ncand; ult_tam[0] = max(ult_tam[0], tam)
        return None

    t_ini = time.time()
    resto = tempo - (t_ini - t0)
    rr = busca(ALG, [('1', 1.0), ('2', 2.0)], t_ini + 0.3 * resto, 'só contas simples')
    if rr: return rr
    if tem_unid:
        # as grandezas como vieram (sem juntar em grupos), procurando duas fórmulas que se encontram no meio
        crus = [(nomes[j], Xr[:, j]) for j in range(n)]
        rr = busca(ALG, [('1', 1.0), ('2', 2.0)], t_ini + 0.5 * resto, 'grandezas como vieram', folhas=crus, meio=True)
        if rr: return rr
    rr = busca(UN, [('1', 1.0), ('2', 2.0), ('3', 3.0), ('pi', math.pi)], t0 + tempo, 'com funções (exp, sen, ...)')
    if rr: return rr
    rr = resposta_ruido(total[0])
    if rr: return rr
    return dict(estado='NAO_SEI', motivo=f'nenhuma fórmula até o tamanho {ult_tam[0]} passou na conferência', candidatos=total[0],
                melhor_aproximada=(min(cand_r, key=lambda c: c['nota']) if cand_r else None),
                segundos=round(time.time() - t0, 2))



FRACAO_TERMOS = 0.25   # parte do tempo para o motor de somas de termos (termos.py)


def descobrir(X, y, nomes, unidades=None, unidade_alvo=None, tempo=100.0, max_cand=2_500_000, semente=0):
    """Descobre a lei. Junta dois motores:
    - termos.py (somas de termos com coeficientes e frações de somas): roda primeiro, com 1/4 do tempo.
      Se acha uma soma EXATA (confere em medidas separadas), responde na hora.
    - a busca principal (produtos, potências, funções, análise dimensional), com o resto do tempo.
    Com ruído, se os dois respondem "acho", fica a que erra menos nas medidas separadas pela própria Drenda
    (empate: a mais curta)."""
    t0 = time.time()
    X = np.asarray(X, float); y = np.asarray(y, float)
    rt = None
    try:
        from . import termos
        rt = termos.descobrir_termos(X, y, nomes, tempo=FRACAO_TERMOS * tempo, semente=semente)
    except Exception as e:
        rt = dict(estado='NAO_SEI', motivo='termos: ' + repr(e)[:120])
    if rt.get('estado') == 'OK' and rt.get('certeza') == 'sei':
        return rt
    resto = max(1.0, tempo - (time.time() - t0))
    rp = _descobrir_principal(X, y, nomes, unidades, unidade_alvo, tempo=resto, max_cand=max_cand, semente=semente)
    if rt.get('estado') != 'OK': return rp
    if rp.get('estado') != 'OK': return rt
    if rp.get('certeza') == 'sei': return rp
    # os dois só "acham": compara nas medidas que nenhum dos dois usou para escolher os números (último terço, sorteio próprio)
    perm = np.random.default_rng(semente + 12345).permutation(len(y))[: max(20, len(y) // 3)]
    def erro(f):
        try:
            p = avaliar(f, X[perm], nomes)
            if not np.all(np.isfinite(p)): return float('inf')
            return float(np.sqrt(np.mean((p - y[perm]) ** 2)))
        except Exception:
            return float('inf')
    ep, et = erro(rp['formula']), erro(rt['formula'])
    if et < 0.98 * ep: return rt
    if ep < 0.98 * et: return rp
    return rt if _complexidade(rt['formula']) < _complexidade(rp['formula']) else rp


def avaliar(formula, X, nomes):
    X = np.asarray(X, float)
    d = dict(AMB)
    for j, nm in enumerate(nomes): d[nm] = X[:, j]
    with np.errstate(all='ignore'):
        return eval(formula, {'__builtins__': {}}, d) * np.ones(len(X))
