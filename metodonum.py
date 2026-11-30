import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sympy as sp
from sympy.parsing.sympy_parser import (
    parse_expr,
    standard_transformations,
    implicit_multiplication_application,
    convert_xor
)
from scipy.interpolate import lagrange, CubicSpline

# --- CONFIGURACIÓN GENERAL ---
st.set_page_config(page_title="Calculadora de Métodos Numéricos", layout="centered")

# --- PARSER FLEXIBLE Y COMPONENTE DE ENTRADA MATEMÁTICA ---
TRANSFORMATIONS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)

def parsear_funcion(expr_str, variables_str=("x",)):
    s = (
        expr_str.strip()
        .replace("sen(", "sin(")
        .replace("tg(", "tan(")
        .replace("ln(", "log(")
        .replace("√(", "sqrt(")
        .replace("π", "pi")
        .replace("e^(", "exp(")
    )
    local_dict = {v: sp.Symbol(v) for v in variables_str}
    local_dict.update({
        "e": sp.E,
        "pi": sp.pi,
        "sin": sp.sin,
        "cos": sp.cos,
        "tan": sp.tan,
        "exp": sp.exp,
        "log": sp.log,
        "sqrt": sp.sqrt,
    })
    return parse_expr(s, local_dict=local_dict, transformations=TRANSFORMATIONS)

def input_matematica(label, default_val, key, variables=("x",), extra_botones=None):
    if key not in st.session_state:
        st.session_state[key] = default_val

    st.markdown(f"**{label}**")
    botones = [
        ("x²", "^2"),
        ("^", "^"),
        ("√()", "sqrt()"),
        ("sen()", "sen()"),
        ("cos()", "cos()"),
        ("tan()", "tan()"),
        ("e^()", "e^()"),
        ("ln()", "ln()"),
        ("π", "pi"),
    ]
    if extra_botones:
        botones = extra_botones + botones

    cols = st.columns(len(botones))
    for idx, (etiqueta, token) in enumerate(botones):
        if cols[idx].button(etiqueta, key=f"{key}_btn_{idx}", use_container_width=True):
            st.session_state[key] = st.session_state[key] + token

    val_str = st.text_input(
        label,
        key=key,
        label_visibility="collapsed"
    )

    try:
        if val_str.strip():
            expr_preview = parsear_funcion(val_str, variables_str=variables)
            st.caption("Vista previa:")
            st.latex(sp.latex(expr_preview))
    except Exception:
        st.caption("⚠️ Revisa los paréntesis o símbolos de la expresión.")

    return val_str

# --- MENÚ LATERAL ---
st.sidebar.title("🧭 Navegación")
st.sidebar.markdown("""
**Autores:**
- Justin Mateus Trujillo Solis
- Merino Montalvan Melanny Jeimy
- Lazo Tovar Danna
- Loayza Montero Jhaneth
""")
tema = st.sidebar.radio(
    "Selecciona el tema:",
    (
        "1. Interpolación",
        "2. Raíces de Ecuaciones",
        "3. Derivación Numérica",
        "4. Integración Numérica",
        "5. Ecuaciones Diferenciales"
    )
)

# ==============================================================================
# TEMA 1: INTERPOLACIÓN (TABLA DINÁMICA + ECUACIÓN DEL POLINOMIO + COEFICIENTES)
# ==============================================================================
if tema == "1. Interpolación":
    def tabla_diferencias_newton(x_data, y_data):
        n = len(x_data)
        coef = np.zeros([n, n])
        coef[:, 0] = y_data
        for j in range(1, n):
            for i in range(n - j):
                coef[i][j] = (coef[i + 1][j - 1] - coef[i][j - 1]) / (x_data[i + j] - x_data[i])
        return coef

    def evaluar_newton(coef_diag, x_data, x_eval):
        n = len(coef_diag)
        p = coef_diag[n - 1]
        for k in range(1, n):
            p = coef_diag[n - 1 - k] + (x_eval - x_data[n - 1 - k]) * p
        return p

    st.title("📊 Calculadora de Interpolación")
    st.markdown("Calcula valores interpolados, coeficientes y polinomios mediante **Lagrange, Newton, Matricial y Splines Cúbicos**.")

    metodo_entrada = st.radio(
        "¿Cómo deseas ingresar los datos?",
        ("Tabla interactiva (Agregar / quitar filas)", "Subir archivo Excel (.xlsx)"),
        horizontal=True
    )

    x_puntos, y_puntos = [], []

    if metodo_entrada == "Tabla interactiva (Agregar / quitar filas)":
        st.caption("Haz clic en las celdas para editar, usa el símbolo **+** abajo para agregar filas o selecciona una fila y presiona **Supr** para quitarla.")
        df_inicial = pd.DataFrame({
            "X": [0.0, 1.0, 2.0, 3.0],
            "Y": [1.0, 2.7183, 7.3891, 20.0855]
        })
        df_editado = st.data_editor(
            df_inicial,
            num_rows="dynamic",
            use_container_width=True,
            key="tabla_interp_editor"
        )
        df_limpio = df_editado.dropna(subset=["X", "Y"])
        x_puntos = df_limpio["X"].astype(float).tolist()
        y_puntos = df_limpio["Y"].astype(float).tolist()
    else:
        archivo = st.file_uploader("Sube un Excel con columnas llamadas 'X' y 'Y'", type=["xlsx"])
        if archivo is not None:
            df_excel = pd.read_excel(archivo)
            if "X" in df_excel.columns and "Y" in df_excel.columns:
                df_limpio = df_excel[["X", "Y"]].dropna()
                x_puntos = df_limpio["X"].astype(float).tolist()
                y_puntos = df_limpio["Y"].astype(float).tolist()
                st.dataframe(df_limpio, use_container_width=True)
            else:
                st.error("El archivo Excel debe tener las columnas llamadas exactamente 'X' y 'Y'.")

    if len(x_puntos) >= 2:
        x_arr = np.array(x_puntos, dtype=float)
        y_arr = np.array(y_puntos, dtype=float)

        if len(np.unique(x_arr)) != len(x_arr):
            st.error("Existen valores de X repetidos. Asegúrate de que todos los valores de X sean distintos.")
        else:
            orden = np.argsort(x_arr)
            x_arr = x_arr[orden]
            y_arr = y_arr[orden]

            col_ev, col_met = st.columns([1, 2])
            with col_ev:
                x_eval = st.number_input(
                    "Valor de X a interpolar:",
                    value=float(np.mean(x_arr)),
                    step=0.1,
                    format="%.4f"
                )
            with col_met:
                metodo_interp = st.selectbox(
                    "Selecciona el método de interpolación:",
                    ("Todos (Comparativa)", "Lagrange", "Newton (Diferencias Divididas)", "Matricial (Vandermonde)", "Splines Cúbicos")
                )

            if st.button("Calcular Interpolación", type="primary"):
                resultados = {}
                x_graf = np.linspace(min(x_arr), max(x_arr), 300)
                x_sym = sp.symbols('x')

                fig, ax = plt.subplots(figsize=(8, 4))
                ax.scatter(x_arr, y_arr, color="red", zorder=5, label="Datos originales")

                poly_lag = lagrange(x_arr, y_arr)
                val_lag = float(poly_lag(x_eval))
                if metodo_interp in ["Todos (Comparativa)", "Lagrange"]:
                    resultados["Lagrange"] = val_lag
                    ax.plot(x_graf, poly_lag(x_graf), "--", label="Lagrange")

                tabla_new = tabla_diferencias_newton(x_arr, y_arr)
                coef_new = tabla_new[0, :]
                val_new = float(evaluar_newton(coef_new, x_arr, x_eval))
                if metodo_interp in ["Todos (Comparativa)", "Newton (Diferencias Divididas)"]:
                    resultados["Newton"] = val_new
                    if metodo_interp != "Todos (Comparativa)":
                        ax.plot(x_graf, [evaluar_newton(coef_new, x_arr, xi) for xi in x_graf], "-.", label="Newton")

                V = np.vander(x_arr, increasing=True)
                coef_mat = np.linalg.solve(V, y_arr)
                val_mat = float(sum(coef_mat[i] * (x_eval ** i) for i in range(len(coef_mat))))
                if metodo_interp in ["Todos (Comparativa)", "Matricial (Vandermonde)"]:
                    resultados["Matricial"] = val_mat
                    if metodo_interp != "Todos (Comparativa)":
                        ax.plot(x_graf, [sum(coef_mat[i] * (xi ** i) for i in range(len(coef_mat))) for xi in x_graf], ":", label="Matricial")

                cs = CubicSpline(x_arr, y_arr)
                val_cs = float(cs(x_eval))
                if metodo_interp in ["Todos (Comparativa)", "Splines Cúbicos"]:
                    resultados["Splines Cúbicos"] = val_cs
                    ax.plot(x_graf, cs(x_graf), "-", linewidth=2, label="Splines Cúbicos")

                st.subheader(f"Resultados en X = {x_eval}")
                df_res = pd.DataFrame(list(resultados.items()), columns=["Método", "Valor Interpolado Y"])
                df_res["Valor Interpolado Y"] = df_res["Valor Interpolado Y"].map("{:.6f}".format)
                st.table(df_res)

                with st.expander("📝 Ver Polinomio de Interpolación y Valores de las Variables", expanded=True):
                    poly_expr = sum(round(float(coef_mat[i]), 6) * (x_sym ** i) for i in range(len(coef_mat)))
                    st.markdown("**Polinomio Interpolador Resultante $P(x)$:**")
                    st.latex(r"P(x) = " + sp.latex(poly_expr))

                    if metodo_interp in ["Todos (Comparativa)", "Matricial (Vandermonde)"]:
                        st.markdown("**1. Valores de las variables / coeficientes del polinomio ($a_0, a_1, \dots, a_n$):**")
                        df_vars = pd.DataFrame({
                            "Variable": [f"a_{i} (coef. x^{i})" for i in range(len(coef_mat))],
                            "Valor": [f"{c:.6f}" for c in coef_mat]
                        })
                        st.dataframe(df_vars, use_container_width=True)

                    if metodo_interp in ["Todos (Comparativa)", "Newton (Diferencias Divididas)"]:
                        st.markdown("**2. Tabla de Diferencias Divididas de Newton ($b_0, b_1, \dots, b_n$):**")
                        cols_new = ["Y (Orden 0)"] + [f"Orden {j}" for j in range(1, len(x_arr))]
                        df_diff_new = pd.DataFrame(tabla_new, columns=cols_new)
                        df_diff_new.insert(0, "X", x_arr)
                        st.dataframe(df_diff_new.style.format("{:.6f}"), use_container_width=True)

                    if metodo_interp in ["Todos (Comparativa)", "Lagrange"]:
                        st.markdown("**3. Polinomios Base de Lagrange $L_i(x)$:**")
                        for i in range(len(x_arr)):
                            num_str = " · ".join([f"(x - {x_arr[j]})" for j in range(len(x_arr)) if j != i])
                            den_val = np.prod([x_arr[i] - x_arr[j] for j in range(len(x_arr)) if j != i])
                            st.markdown(f"- $L_{i}(x) = \\frac{{{num_str}}}{{{den_val:.4f}}}$  (multiplicado por $y_{i} = {y_arr[i]}$)")

                    if metodo_interp in ["Todos (Comparativa)", "Splines Cúbicos"]:
                        st.markdown("**4. Coeficientes por tramo de Splines Cúbicos $S_i(x) = c_3(x-x_i)^3 + c_2(x-x_i)^2 + c_1(x-x_i) + c_0$:**")
                        tramos = []
                        for i in range(len(x_arr) - 1):
                            tramos.append({
                                "Tramo": f"[{x_arr[i]}, {x_arr[i+1]}]",
                                "c₃ (x³)": f"{cs.c[0, i]:.6f}",
                                "c₂ (x²)": f"{cs.c[1, i]:.6f}",
                                "c₁ (x)": f"{cs.c[2, i]:.6f}",
                                "c₀ (indep.)": f"{cs.c[3, i]:.6f}"
                            })
                        st.dataframe(pd.DataFrame(tramos), use_container_width=True)

                ax.scatter([x_eval], [list(resultados.values())[0]], color="green", s=80, zorder=6, label=f"Punto X={x_eval}")
                ax.grid(True, linestyle="--", alpha=0.5)
                ax.legend()
                ax.set_xlabel("X")
                ax.set_ylabel("Y")
                ax.set_title("Curva de Interpolación")
                st.pyplot(fig)

    else:
        st.warning("Ingresa al menos 2 filas válidas en la tabla para poder interpolar.")

# ==============================================================================
# TEMA 2: RAÍCES DE ECUACIONES
# ==============================================================================
elif tema == "2. Raíces de Ecuaciones":
    st.title("🔍 Raíces de Ecuaciones No Lineales")
    st.markdown("Encuentra las raíces $f(x) = 0$ mediante **Método Gráfico, Bisección, Newton-Raphson y Secante**.")

    func_str = input_matematica("Ingresa la función f(x):", "x^3 - x - 2", key="raiz_func")

    metodo_raiz = st.selectbox(
        "Selecciona el método:",
        ("Método Gráfico", "Bisección", "Newton-Raphson", "Secante")
    )

    col1, col2, col3 = st.columns(3)
    if metodo_raiz == "Método Gráfico":
        with col1:
            x_min = st.number_input("Límite inferior (x_min):", value=-3.0)
        with col2:
            x_max = st.number_input("Límite superior (x_max):", value=3.0)
    elif metodo_raiz == "Bisección":
        with col1:
            a_val = st.number_input("Extremo izquierdo (a):", value=1.0)
        with col2:
            b_val = st.number_input("Extremo derecho (b):", value=2.0)
        with col3:
            tol = st.number_input("Tolerancia:", value=0.0001, format="%.6f")
    elif metodo_raiz == "Newton-Raphson":
        with col1:
            x0_val = st.number_input("Valor inicial (x₀):", value=1.5)
        with col2:
            tol = st.number_input("Tolerancia:", value=0.0001, format="%.6f")
        with col3:
            max_iter = st.number_input("Máx. iteraciones:", value=50, step=1)
    elif metodo_raiz == "Secante":
        with col1:
            x0_val = st.number_input("Primer punto (x₀):", value=1.0)
        with col2:
            x1_val = st.number_input("Segundo punto (x₁):", value=2.0)
        with col3:
            tol = st.number_input("Tolerancia:", value=0.0001, format="%.6f")

    if st.button("Calcular Raíz", type="primary"):
        try:
            x_sym = sp.symbols('x')
            expr = parsear_funcion(func_str, ("x",))
            f_num = sp.lambdify(x_sym, expr, 'numpy')

            if metodo_raiz == "Método Gráfico":
                x_vals = np.linspace(x_min, x_max, 500)
                y_vals = f_num(x_vals)
                fig, ax = plt.subplots(figsize=(8, 4))
                ax.plot(x_vals, y_vals, label=f"f(x) = {func_str}", color="#1f77b4")
                ax.axhline(0, color="black", linewidth=1)
                ax.grid(True, linestyle="--", alpha=0.5)
                ax.legend()
                ax.set_title("Exploración Gráfica de Raíces")
                st.pyplot(fig)

            elif metodo_raiz == "Bisección":
                a, b = float(a_val), float(b_val)
                if f_num(a) * f_num(b) >= 0:
                    st.error("No se garantiza una raíz en [a, b]: f(a) y f(b) deben tener signos opuestos.")
                else:
                    historial = []
                    c = a
                    for it in range(1, 101):
                        c_ant = c
                        c = (a + b) / 2.0
                        fc = float(f_num(c))
                        err = abs(c - c_ant) if it > 1 else abs(b - a)
                        historial.append({"Iteración": it, "a": a, "b": b, "xr (Raíz)": c, "f(xr)": fc, "Error": err})
                        if abs(fc) < 1e-12 or err < tol:
                            break
                        if f_num(a) * fc < 0:
                            b = c
                        else:
                            a = c
                    st.success(f"**Raíz aproximada encontrada:** `{c:.6f}`")
                    st.dataframe(pd.DataFrame(historial))

                    fig, ax = plt.subplots(figsize=(8, 4))
                    x_g = np.linspace(float(a_val) - 1, float(b_val) + 1, 300)
                    ax.plot(x_g, f_num(x_g), label=f"f(x) = {func_str}")
                    ax.axhline(0, color="black", linewidth=1)
                    ax.scatter([c], [0], color="red", zorder=5, label=f"Raíz ≈ {c:.5f}")
                    ax.grid(True, linestyle="--", alpha=0.5)
                    ax.legend()
                    st.pyplot(fig)

            elif metodo_raiz == "Newton-Raphson":
                df_expr = sp.diff(expr, x_sym)
                df_num = sp.lambdify(x_sym, df_expr, 'numpy')
                st.latex(r"f'(x) = " + sp.latex(df_expr))

                x_curr = float(x0_val)
                historial = []
                convergio = False
                for it in range(1, int(max_iter) + 1):
                    fx = float(f_num(x_curr))
                    dfx = float(df_num(x_curr))
                    if abs(dfx) < 1e-14:
                        st.error("Derivada cercana a cero. El método se detuvo.")
                        break
                    x_next = x_curr - fx / dfx
                    err = abs(x_next - x_curr)
                    historial.append({"Iteración": it, "x_i": x_curr, "f(x_i)": fx, "f'(x_i)": dfx, "x_{i+1}": x_next, "Error": err})
                    x_curr = x_next
                    if err < tol:
                        convergio = True
                        break

                if convergio:
                    st.success(f"**Raíz aproximada encontrada:** `{x_curr:.6f}`")
                else:
                    st.warning(f"Última aproximación tras {len(historial)} iteraciones: `{x_curr:.6f}`")
                st.dataframe(pd.DataFrame(historial))

                fig, ax = plt.subplots(figsize=(8, 4))
                x_g = np.linspace(x_curr - 2.5, x_curr + 2.5, 300)
                ax.plot(x_g, f_num(x_g), label=f"f(x) = {func_str}")
                ax.axhline(0, color="black", linewidth=1)
                ax.scatter([x_curr], [0], color="red", zorder=5, label=f"Raíz ≈ {x_curr:.5f}")
                ax.grid(True, linestyle="--", alpha=0.5)
                ax.legend()
                st.pyplot(fig)

            elif metodo_raiz == "Secante":
                x0, x1 = float(x0_val), float(x1_val)
                historial = []
                for it in range(1, 101):
                    f0, f1 = float(f_num(x0)), float(f_num(x1))
                    if abs(f1 - f0) < 1e-14:
                        st.error("División por cero en la secante.")
                        break
                    x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
                    err = abs(x2 - x1)
                    historial.append({"Iteración": it, "x_{i-1}": x0, "x_i": x1, "x_{i+1}": x2, "f(x_{i+1})": float(f_num(x2)), "Error": err})
                    x0, x1 = x1, x2
                    if err < tol:
                        break
                st.success(f"**Raíz aproximada encontrada:** `{x1:.6f}`")
                st.dataframe(pd.DataFrame(historial))

                fig, ax = plt.subplots(figsize=(8, 4))
                x_g = np.linspace(x1 - 2.5, x1 + 2.5, 300)
                ax.plot(x_g, f_num(x_g), label=f"f(x) = {func_str}")
                ax.axhline(0, color="black", linewidth=1)
                ax.scatter([x1], [0], color="red", zorder=5, label=f"Raíz ≈ {x1:.5f}")
                ax.grid(True, linestyle="--", alpha=0.5)
                ax.legend()
                st.pyplot(fig)

        except Exception as e:
            st.error(f"Error al evaluar la función: {e}. Revisa la vista previa de tu expresión.")

# ==============================================================================
# TEMA 3: DERIVACIÓN NUMÉRICA (DIFERENCIAS FINITAS E INTERPOLANTE)
# ==============================================================================
elif tema == "3. Derivación Numérica":
    st.title("📈 Derivación Numérica")
    st.markdown("Cálculo de derivadas $f'(x)$, $f''(x)$, $f'''(x)$ y $f^{(4)}(x)$ mediante **Diferencias Finitas** y **Polinomio Interpolante**.")

    modo_deriv = st.radio(
        "Modo de entrada de datos:",
        ("Función Analítica f(x)", "Datos Tabulados (X, Y)"),
        horizontal=True
    )

    orden_map = {
        "Primera Derivada f'(x)": 1,
        "Segunda Derivada f''(x)": 2,
        "Tercera Derivada f'''(x)": 3,
        "Cuarta Derivada f⁽⁴⁾(x)": 4
    }

    if modo_deriv == "Función Analítica f(x)":
        func_str = input_matematica("Función f(x):", "tan(x)", key="deriv_func")

        col2, col3, col4 = st.columns([1, 1, 1.5])
        with col2:
            x0 = st.number_input("Punto a evaluar (x₀):", value=1.0, format="%.4f", key="deriv_x0")
        with col3:
            h = st.number_input("Tamaño de paso (h):", value=0.05, min_value=1e-7, format="%.5f", key="deriv_h")
        with col4:
            orden_label = st.selectbox("Orden de la derivada:", list(orden_map.keys()))

        orden = orden_map[orden_label]

        if st.button("Calcular Derivadas", type="primary"):
            try:
                x_sym = sp.symbols('x')
                expr = parsear_funcion(func_str, ("x",))
                f_num = sp.lambdify(x_sym, expr, 'numpy')

                d_exact_expr = sp.diff(expr, x_sym, orden)
                d_exact_num = sp.lambdify(x_sym, d_exact_expr, 'numpy')
                val_exacto = float(d_exact_expr.subs(x_sym, x0))

                nodos_k = range(-4, 5)
                nodos_x = [x0 + k * h for k in nodos_k]
                nodos_y = [float(f_num(xk)) for xk in nodos_x]

                if orden == 1:
                    prog = (f_num(x0 + h) - f_num(x0)) / h
                    regr = (f_num(x0) - f_num(x0 - h)) / h
                    cent = (f_num(x0 + h) - f_num(x0 - h)) / (2 * h)
                    formula_prog = rf"\frac{{f({x0+h:.4f}) - f({x0:.4f})}}{{{h}}} = \frac{{{f_num(x0+h):.6f} - {f_num(x0):.6f}}}{{{h}}} = {prog:.6f}"
                    formula_regr = rf"\frac{{f({x0:.4f}) - f({x0-h:.4f})}}{{{h}}} = \frac{{{f_num(x0):.6f} - {f_num(x0-h):.6f}}}{{{h}}} = {regr:.6f}"
                    formula_cent = rf"\frac{{f({x0+h:.4f}) - f({x0-h:.4f})}}{{2({h})}} = \frac{{{f_num(x0+h):.6f} - {f_num(x0-h):.6f}}}{{{2*h}}} = {cent:.6f}"
                elif orden == 2:
                    prog = (f_num(x0 + 2 * h) - 2 * f_num(x0 + h) + f_num(x0)) / (h ** 2)
                    regr = (f_num(x0) - 2 * f_num(x0 - h) + f_num(x0 - 2 * h)) / (h ** 2)
                    cent = (f_num(x0 + h) - 2 * f_num(x0) + f_num(x0 - h)) / (h ** 2)
                    formula_prog = rf"\frac{{f(x_0+2h) - 2f(x_0+h) + f(x_0)}}{{h^2}} = {prog:.6f}"
                    formula_regr = rf"\frac{{f(x_0) - 2f(x_0-h) + f(x_0-2h)}}{{h^2}} = {regr:.6f}"
                    formula_cent = rf"\frac{{f(x_0+h) - 2f(x_0) + f(x_0-h)}}{{h^2}} = {cent:.6f}"
                elif orden == 3:
                    prog = (-f_num(x0) + 3 * f_num(x0 + h) - 3 * f_num(x0 + 2 * h) + f_num(x0 + 3 * h)) / (h ** 3)
                    regr = (-f_num(x0 - 3 * h) + 3 * f_num(x0 - 2 * h) - 3 * f_num(x0 - h) + f_num(x0)) / (h ** 3)
                    cent = (f_num(x0 + 2 * h) - 2 * f_num(x0 + h) + 2 * f_num(x0 - h) - f_num(x0 - 2 * h)) / (2 * (h ** 3))
                    formula_prog = rf"\frac{{-f(x_0) + 3f(x_0+h) - 3f(x_0+2h) + f(x_0+3h)}}{{h^3}} = {prog:.6f}"
                    formula_regr = rf"\frac{{-f(x_0-3h) + 3f(x_0-2h) - 3f(x_0-h) + f(x_0)}}{{h^3}} = {regr:.6f}"
                    formula_cent = rf"\frac{{f(x_0+2h) - 2f(x_0+h) + 2f(x_0-h) - f(x_0-2h)}}{{2h^3}} = {cent:.6f}"
                elif orden == 4:
                    prog = (f_num(x0) - 4 * f_num(x0 + h) + 6 * f_num(x0 + 2 * h) - 4 * f_num(x0 + 3 * h) + f_num(x0 + 4 * h)) / (h ** 4)
                    regr = (f_num(x0 - 4 * h) - 4 * f_num(x0 - 3 * h) + 6 * f_num(x0 - 2 * h) - 4 * f_num(x0 - h) + f_num(x0)) / (h ** 4)
                    cent = (f_num(x0 + 2 * h) - 4 * f_num(x0 + h) + 6 * f_num(x0) - 4 * f_num(x0 - h) + f_num(x0 - 2 * h)) / (h ** 4)
                    formula_prog = rf"\frac{{f(x_0) - 4f(x_0+h) + 6f(x_0+2h) - 4f(x_0+3h) + f(x_0+4h)}}{{h^4}} = {prog:.6f}"
                    formula_regr = rf"\frac{{f(x_0-4h) - 4f(x_0-3h) + 6f(x_0-2h) - 4f(x_0-h) + f(x_0)}}{{h^4}} = {regr:.6f}"
                    formula_cent = rf"\frac{{f(x_0+2h) - 4f(x_0+h) + 6f(x_0) - 4f(x_0-h) + f(x_0-2h)}}{{h^4}} = {cent:.6f}"

                st.latex(rf"f^{{({orden})}}(x) = " + sp.latex(d_exact_expr))
                st.info(f"**Valor Exacto Analítico:** `{val_exacto:.8f}`")

                def calc_err(aprox, exact):
                    if abs(exact) > 1e-12:
                        return abs((exact - aprox) / exact) * 100
                    return abs(exact - aprox) * 100

                df_res = pd.DataFrame({
                    "Método de Diferencias": ["Progresivas (Hacia Adelante)", "Regresivas (Hacia Atrás)", "Centrales O(h²)"],
                    "Valor Aproximado": [f"{prog:.6f}", f"{regr:.6f}", f"{cent:.6f}"],
                    "Error Absoluto": [f"{abs(val_exacto - prog):.6f}", f"{abs(val_exacto - regr):.6f}", f"{abs(val_exacto - cent):.6f}"],
                    "Error Relativo (%)": [f"{calc_err(prog, val_exacto):.4f} %", f"{calc_err(regr, val_exacto):.4f} %", f"{calc_err(cent, val_exacto):.4f} %"]
                })
                st.table(df_res)

                with st.expander("📝 Ver procedimiento paso a paso (Nodos evaluados y fórmulas)", expanded=True):
                    df_nodos = pd.DataFrame({
                        "Posición": [f"x₀ {k:+d}h" if k != 0 else "x₀ (Punto central)" for k in nodos_k],
                        "x": [f"{xk:.5f}" for xk in nodos_x],
                        "f(x)": [f"{yk:.6f}" for yk in nodos_y]
                    })
                    st.dataframe(df_nodos, use_container_width=True)
                    st.latex(formula_prog)
                    st.latex(formula_regr)
                    st.latex(formula_cent)

                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
                margen = max(3 * h, 0.05)
                x_zoom = np.linspace(x0 - margen, x0 + margen, 200)
                y_zoom = [float(f_num(xi)) for xi in x_zoom]

                ax1.plot(x_zoom, y_zoom, color="#1f77b4", linewidth=2, label="f(x) (Zoom local)")
                pts_x = [x0 - h, x0, x0 + h]
                pts_y = [float(f_num(px)) for px in pts_x]
                ax1.scatter(pts_x, pts_y, color="red", zorder=6, s=45, label="Nodos x₀-h, x₀, x₀+h")
                ax1.plot([x0, x0 + h], [pts_y[1], pts_y[2]], "--", color="#2ca02c", linewidth=1.6, label="Secante Progresiva")
                ax1.plot([x0 - h, x0], [pts_y[0], pts_y[1]], "--", color="#9467bd", linewidth=1.6, label="Secante Regresiva")
                ax1.plot([x0 - h, x0 + h], [pts_y[0], pts_y[2]], "-.", color="#ff7f0e", linewidth=1.8, label="Secante Central")
                ax1.axvline(x0, color="gray", linestyle=":", alpha=0.7)
                ax1.grid(True, linestyle="--", alpha=0.4)
                ax1.legend(fontsize=8)
                ax1.set_title(f"1. Nodos y Secantes en [x₀ ± {margen:.2f}]")

                y_deriv_zoom = [float(d_exact_num(xi)) for xi in x_zoom]
                ax2.plot(x_zoom, y_deriv_zoom, color="#d62728", linewidth=2, label=f"Derivada f^({orden})(x)")
                ax2.scatter([x0], [val_exacto], color="black", zorder=6, s=55, label=f"Exacta = {val_exacto:.2f}")
                ax2.scatter([x0], [cent], color="#ff7f0e", zorder=7, s=45, marker="x", label=f"Central = {cent:.2f}")
                ax2.grid(True, linestyle="--", alpha=0.4)
                ax2.legend(fontsize=8)
                ax2.set_title(f"2. Curva de la Derivada Orden {orden}")

                plt.tight_layout()
                st.pyplot(fig)

            except Exception as e:
                st.error(f"Error al procesar la función: {e}")

    else:
        st.caption("Edita los datos o agrega/quita filas con **+** y **Supr**:")
        df_dtab_init = pd.DataFrame({
            "X": [0.0, 0.1, 0.2, 0.3, 0.4],
            "f(X)": [0.000000, 0.078348, 0.138910, 0.192916, 0.244981]
        })
        df_dtab_ed = st.data_editor(df_dtab_init, num_rows="dynamic", use_container_width=True, key="dtab_editor")
        df_dtab_clean = df_dtab_ed.dropna(subset=["X", "f(X)"])

        col3, col4 = st.columns(2)
        with col3:
            x_eval_tab = st.number_input("Punto X a evaluar:", value=0.2, format="%.4f", key="dtab_eval")
        with col4:
            orden_tab_label = st.selectbox("Derivada a calcular:", ["Primera Derivada f'(x)", "Segunda Derivada f''(x)"], key="dtab_ord")

        if st.button("Calcular Derivada desde Tabla", type="primary"):
            try:
                xs = df_dtab_clean["X"].astype(float).to_numpy()
                ys = df_dtab_clean["f(X)"].astype(float).to_numpy()

                if len(xs) < 3:
                    st.error("Ingresa al menos 3 puntos en la tabla.")
                else:
                    orden_t = 1 if "Primera" in orden_tab_label else 2
                    diffs = np.diff(xs)
                    es_equiespaciado = np.allclose(diffs, diffs[0], atol=1e-6)
                    idx_match = np.where(np.isclose(xs, x_eval_tab, atol=1e-6))[0]

                    resultados_tab = []
                    pasos_texto = []

                    if es_equiespaciado and len(idx_match) > 0:
                        i = int(idx_match[0])
                        h_tab = float(diffs[0])
                        st.info(f"Datos equiespaciados detectados con paso constante **h = {h_tab:.4f}**.")

                        if orden_t == 1:
                            if i + 1 < len(xs):
                                val_p = (ys[i+1] - ys[i]) / h_tab
                                resultados_tab.append(("Diferencias Progresivas", f"{val_p:.6f}"))
                                pasos_texto.append(f"**Progresiva:** ({ys[i+1]} - {ys[i]}) / {h_tab} = **{val_p:.6f}**")
                            if i - 1 >= 0:
                                val_r = (ys[i] - ys[i-1]) / h_tab
                                resultados_tab.append(("Diferencias Regresivas", f"{val_r:.6f}"))
                                pasos_texto.append(f"**Regresiva:** ({ys[i]} - {ys[i-1]}) / {h_tab} = **{val_r:.6f}**")
                            if i - 1 >= 0 and i + 1 < len(xs):
                                val_c = (ys[i+1] - ys[i-1]) / (2 * h_tab)
                                resultados_tab.append(("Diferencias Centrales O(h²)", f"{val_c:.6f}"))
                                pasos_texto.append(f"**Central:** ({ys[i+1]} - {ys[i-1]}) / (2 · {h_tab}) = **{val_c:.6f}**")
                        else:
                            if i + 2 < len(xs):
                                val_p = (ys[i+2] - 2*ys[i+1] + ys[i]) / (h_tab**2)
                                resultados_tab.append(("Diferencias Progresivas", f"{val_p:.6f}"))
                                pasos_texto.append(f"**Progresiva:** ({ys[i+2]} - 2·{ys[i+1]} + {ys[i]}) / {h_tab}² = **{val_p:.6f}**")
                            if i - 2 >= 0:
                                val_r = (ys[i] - 2*ys[i-1] + ys[i-2]) / (h_tab**2)
                                resultados_tab.append(("Diferencias Regresivas", f"{val_r:.6f}"))
                                pasos_texto.append(f"**Regresiva:** ({ys[i]} - 2·{ys[i-1]} + {ys[i-2]}) / {h_tab}² = **{val_r:.6f}**")
                            if i - 1 >= 0 and i + 1 < len(xs):
                                val_c = (ys[i+1] - 2*ys[i] + ys[i-1]) / (h_tab**2)
                                resultados_tab.append(("Diferencias Centrales O(h²)", f"{val_c:.6f}"))
                                pasos_texto.append(f"**Central:** ({ys[i+1]} - 2·{ys[i]} + {ys[i-1]}) / {h_tab}² = **{val_c:.6f}**")

                    grado_local = min(len(xs) - 1, 4)
                    idx_cercanos = np.sort(np.argsort(np.abs(xs - x_eval_tab))[:grado_local + 1])
                    poly_local = lagrange(xs[idx_cercanos], ys[idx_cercanos])
                    deriv_poly = np.polyder(poly_local, orden_t)
                    val_poly = float(deriv_poly(x_eval_tab))
                    resultados_tab.append((f"Polinomio Interpolante (grado {grado_local})", f"{val_poly:.6f}"))
                    pasos_texto.append(f"**Polinomio Interpolante local** ajustado con los nodos {xs[idx_cercanos].tolist()} y derivado = **{val_poly:.6f}**")

                    st.table(pd.DataFrame(resultados_tab, columns=["Método Aplicado", f"Valor de {orden_tab_label}"]))
                    with st.expander("📝 Ver procedimiento de cálculo aplicado", expanded=True):
                        for p in pasos_texto:
                            st.markdown(f"- {p}")

            except Exception as e:
                st.error(f"Error en los datos tabulados: {e}")

# ==============================================================================
# TEMA 4: INTEGRACIÓN NUMÉRICA (NEWTON-COTES COMPUESTAS)
# ==============================================================================
elif tema == "4. Integración Numérica":
    st.title("∫ Integración Numérica (Fórmulas Compuestas)")
    st.markdown("Aproximación de $\int_a^b f(x)\,dx$ mediante **Regla del Trapecio, Simpson 1/3 y Simpson 3/8**.")

    def trapecio_compuesto(y_vals, h):
        n = len(y_vals) - 1
        s = y_vals[0] + y_vals[-1]
        for i in range(1, n):
            s += 2.0 * y_vals[i]
        return s * (h / 2.0)

    def simpson_13_compuesto(y_vals, h):
        n = len(y_vals) - 1
        if n % 2 != 0:
            return None
        s = y_vals[0] + y_vals[-1]
        for i in range(1, n, 2):
            s += 4.0 * y_vals[i]
        for j in range(2, n - 1, 2):
            s += 2.0 * y_vals[j]
        return s * (h / 3.0)

    def simpson_38_compuesto(y_vals, h):
        n = len(y_vals) - 1
        if n % 3 != 0:
            return None
        s = y_vals[0] + y_vals[-1]
        for i in range(1, n):
            if i % 3 == 0:
                s += 2.0 * y_vals[i]
            else:
                s += 3.0 * y_vals[i]
        return s * (3.0 * h / 8.0)

    modo_int = st.radio(
        "¿Cómo deseas ingresar el integrando?",
        ("Función Analítica f(x)", "Tabla de Datos (X, Y)"),
        horizontal=True
    )

    if modo_int == "Función Analítica f(x)":
        func_int = input_matematica("Función f(x):", "4x*e^(-x^2)", key="int_func")

        col1, col2, col3 = st.columns(3)
        with col1:
            a_int = st.number_input("Límite inferior (a):", value=0.0, format="%.4f", key="int_a")
        with col2:
            b_int = st.number_input("Límite superior (b):", value=1.5, format="%.4f", key="int_b")
        with col3:
            n_sub = st.number_input("Subintervalos (n):", value=6, min_value=1, step=1, key="int_n")

        if st.button("Calcular Integral", type="primary"):
            try:
                x_sym = sp.symbols('x')
                expr = parsear_funcion(func_int, ("x",))
                f_num = sp.lambdify(x_sym, expr, 'numpy')
                val_exacto = float(sp.integrate(expr, (x_sym, a_int, b_int)).evalf())

                h_int = (b_int - a_int) / n_sub
                x_nodos = np.linspace(a_int, b_int, int(n_sub) + 1)
                y_nodos = np.array([float(f_num(xi)) for xi in x_nodos])

                res_trap = trapecio_compuesto(y_nodos, h_int)
                res_s13 = simpson_13_compuesto(y_nodos, h_int)
                res_s38 = simpson_38_compuesto(y_nodos, h_int)

                st.info(f"**Paso h = `{h_int:.6f}`** | **Valor Exacto de Referencia = `{val_exacto:.6f}`**")

                def err_rel(aprox):
                    if aprox is None:
                        return "No aplica"
                    if abs(val_exacto) > 1e-12:
                        return f"{abs((val_exacto - aprox) / val_exacto) * 100:.6f} %"
                    return f"{abs(val_exacto - aprox) * 100:.6f} %"

                tabla_int = [
                    ["Regla del Trapecio Compuesta", f"{res_trap:.6f}", err_rel(res_trap)],
                    ["Regla de Simpson 1/3 Compuesta", f"{res_s13:.6f}" if res_s13 is not None else "Requiere n par", err_rel(res_s13)],
                    ["Regla de Simpson 3/8 Compuesta", f"{res_s38:.6f}" if res_s38 is not None else "Requiere n múltiplo de 3", err_rel(res_s38)]
                ]
                st.table(pd.DataFrame(tabla_int, columns=["MÉTODO", "VALOR APROXIMADO", "ERROR RELATIVO %"]))

                fig, ax = plt.subplots(figsize=(8, 4))
                x_fino = np.linspace(a_int, b_int, 400)
                y_fino = [float(f_num(xi)) for xi in x_fino]
                ax.plot(x_fino, y_fino, color="#1f77b4", linewidth=2, label=f"f(x) = {func_int}")
                ax.fill_between(x_nodos, y_nodos, color="#1f77b4", alpha=0.25, label=f"Área aproximada (n={n_sub})")
                ax.scatter(x_nodos, y_nodos, color="red", zorder=5, s=30, label="Nodos discretos")
                ax.axhline(0, color="black", linewidth=0.8)
                ax.grid(True, linestyle="--", alpha=0.5)
                ax.legend()
                st.pyplot(fig)

            except Exception as e:
                st.error(f"Error al integrar la función: {e}")

    else:
        st.caption("Edita los valores o agrega/quita filas con **+** y **Supr**:")
        df_int_init = pd.DataFrame({
            "X": [0.0, 0.5, 1.0, 1.5, 2.0],
            "Y": [0.0000, 0.4375, 0.7500, 0.9375, 1.0000]
        })
        df_int_ed = st.data_editor(df_int_init, num_rows="dynamic", use_container_width=True, key="int_editor")
        df_int_clean = df_int_ed.dropna(subset=["X", "Y"])
        val_ref_str = st.text_input("Valor real de referencia (opcional, para Error Relativo %):", value="1.333333", key="int_ref")

        if st.button("Calcular Integral desde Tabla", type="primary"):
            try:
                xs = df_int_clean["X"].astype(float).to_numpy()
                ys = df_int_clean["Y"].astype(float).to_numpy()

                if len(xs) < 2:
                    st.error("Ingresa al menos 2 puntos en la tabla.")
                else:
                    n_tab = len(xs) - 1
                    diffs = np.diff(xs)
                    h_tab = float(np.mean(diffs))

                    res_trap = trapecio_compuesto(ys, h_tab)
                    res_s13 = simpson_13_compuesto(ys, h_tab)
                    res_s38 = simpson_38_compuesto(ys, h_tab)

                    tiene_ref = val_ref_str.strip() != ""
                    val_ref = float(val_ref_str) if tiene_ref else None

                    st.info(f"**Subintervalos n = `{n_tab}`** | **Paso h = `{h_tab:.6f}`**")

                    def err_tab(aprox):
                        if not tiene_ref or aprox is None:
                            return "-"
                        return f"{abs((val_ref - aprox) / val_ref) * 100:.6f} %"

                    tabla_tab = [
                        ["Trapecio", f"{res_trap:.6f}", err_tab(res_trap)],
                        ["Simpson 1/3", f"{res_s13:.6f}" if res_s13 is not None else "No aplica (n impar)", err_tab(res_s13)],
                        ["Simpson 3/8", f"{res_s38:.6f}" if res_s38 is not None else "No aplica (n no múltiplo de 3)", err_tab(res_s38)]
                    ]
                    st.table(pd.DataFrame(tabla_tab, columns=["MÉTODO", "VALOR APROXIMADO", "ERROR RELATIVO %"]))

                    fig, ax = plt.subplots(figsize=(8, 4))
                    ax.plot(xs, ys, "-o", color="#1f77b4", label="Datos experimentales")
                    ax.fill_between(xs, ys, color="#1f77b4", alpha=0.25)
                    ax.grid(True, linestyle="--", alpha=0.5)
                    ax.legend()
                    st.pyplot(fig)

            except Exception as e:
                st.error(f"Error al procesar los datos: {e}")

# ==============================================================================
# TEMA 5: ECUACIONES DIFERENCIALES ORDINARIAS (EULER Y RUNGE-KUTTA 4)
# ==============================================================================
elif tema == "5. Ecuaciones Diferenciales":
    st.title("⚙️ Ecuaciones Diferenciales Ordinarias (PVI)")
    st.markdown("Resolución numérica mediante **Método de Euler** y **Runge-Kutta de 4to Orden (RK4)** para ecuaciones de 1er orden y sistemas de 2do orden.")

    tipo_edo = st.radio(
        "Tipo de problema de valor inicial:",
        ("EDO de 1er Orden: dy/dt = f(t, y)", "Sistema de 2 EDOs (o EDO 2do Orden): y₁', y₂'"),
        horizontal=True
    )

    metodo_edo = st.selectbox(
        "Selecciona el método numérico:",
        ("Comparativa (Euler vs RK4)", "Método de Euler", "Runge-Kutta 4to Orden (RK4)")
    )

    if tipo_edo == "EDO de 1er Orden: dy/dt = f(t, y)":
        f1_str = input_matematica(
            "Ecuación dy/dt = f(t, y):",
            "y - t^2 + 1",
            key="edo1_f",
            variables=("t", "y"),
            extra_botones=[("t", "t"), ("y", "y")]
        )

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            t0 = st.number_input("t inicial (t₀):", value=0.0, format="%.4f", key="edo1_t0")
        with col2:
            y0 = st.number_input("y inicial (y₀):", value=0.5, format="%.4f", key="edo1_y0")
        with col3:
            tf = st.number_input("t final (t_f):", value=1.0, format="%.4f", key="edo1_tf")
        with col4:
            h_edo = st.number_input("Paso (h):", value=0.2, min_value=1e-5, format="%.4f", key="edo1_h")

        if st.button("Resolver EDO", type="primary"):
            try:
                t_s, y_s = sp.symbols('t y')
                f_expr = parsear_funcion(f1_str, ("t", "y"))
                f_fn = sp.lambdify((t_s, y_s), f_expr, 'numpy')

                n_pasos = int(round((tf - t0) / h_edo))
                ts = [t0]
                ys_euler = [y0]
                ys_rk4 = [y0]
                detalle_rk4 = []

                t_curr = t0
                ye = y0
                yr = y0

                for step in range(1, n_pasos + 1):
                    ye_next = ye + h_edo * float(f_fn(t_curr, ye))

                    k1 = float(f_fn(t_curr, yr))
                    k2 = float(f_fn(t_curr + h_edo / 2.0, yr + (h_edo / 2.0) * k1))
                    k3 = float(f_fn(t_curr + h_edo / 2.0, yr + (h_edo / 2.0) * k2))
                    k4 = float(f_fn(t_curr + h_edo, yr + h_edo * k3))
                    yr_next = yr + (h_edo / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

                    detalle_rk4.append({
                        "Iteración": step,
                        "t_n": round(t_curr, 5),
                        "y_n (RK4)": round(yr, 6),
                        "k₁": round(k1, 6),
                        "k₂": round(k2, 6),
                        "k₃": round(k3, 6),
                        "k₄": round(k4, 6),
                        "y_{n+1} (RK4)": round(yr_next, 6),
                        "y_{n+1} (Euler)": round(ye_next, 6)
                    })

                    t_curr += h_edo
                    ye, yr = ye_next, yr_next
                    ts.append(t_curr)
                    ys_euler.append(ye)
                    ys_rk4.append(yr)

                st.success(f"**Resultado final en t = {ts[-1]:.4f}:**  Euler = `{ys_euler[-1]:.6f}`  |  RK4 = `{ys_rk4[-1]:.6f}`")
                st.dataframe(pd.DataFrame(detalle_rk4), use_container_width=True)

                fig, ax = plt.subplots(figsize=(8, 4))
                if metodo_edo in ["Comparativa (Euler vs RK4)", "Método de Euler"]:
                    ax.plot(ts, ys_euler, "--o", label="Euler", color="#ff7f0e")
                if metodo_edo in ["Comparativa (Euler vs RK4)", "Runge-Kutta 4to Orden (RK4)"]:
                    ax.plot(ts, ys_rk4, "-s", label="Runge-Kutta 4 (RK4)", color="#1f77b4")
                ax.grid(True, linestyle="--", alpha=0.5)
                ax.legend()
                ax.set_xlabel("t")
                ax.set_ylabel("y(t)")
                ax.set_title("Solución Numérica del Problema de Valor Inicial")
                st.pyplot(fig)

            except Exception as e:
                st.error(f"Error al resolver la EDO: {e}")

    else:
        st.markdown("Ideal para ecuaciones de 2do orden (ej. circuito RLC $q'' + 2q' + 2q = 12$ con $y_1 = q$, $y_2 = i$):")
        f1_sys = input_matematica(
            "dy₁/dt = f₁(t, y₁, y₂):",
            "y2",
            key="sys_f1",
            variables=("t", "y1", "y2"),
            extra_botones=[("t", "t"), ("y₁", "y1"), ("y₂", "y2")]
        )
        f2_sys = input_matematica(
            "dy₂/dt = f₂(t, y₁, y₂):",
            "12 - 2y2 - 2y1",
            key="sys_f2",
            variables=("t", "y1", "y2"),
            extra_botones=[("t", "t"), ("y₁", "y1"), ("y₂", "y2")]
        )

        col1, col2, col3, col4, col5 = st.columns(5)
        with col1:
            t0_s = st.number_input("t₀:", value=0.0, format="%.4f", key="sys_t0")
        with col2:
            y1_0 = st.number_input("y₁(t₀):", value=0.0, format="%.4f", key="sys_y10")
        with col3:
            y2_0 = st.number_input("y₂(t₀):", value=0.0, format="%.4f", key="sys_y20")
        with col4:
            tf_s = st.number_input("t_f:", value=0.5, format="%.4f", key="sys_tf")
        with col5:
            h_s = st.number_input("Paso (h):", value=0.1, min_value=1e-5, format="%.4f", key="sys_h")

        if st.button("Resolver Sistema EDO", type="primary"):
            try:
                t_sym, y1_sym, y2_sym = sp.symbols('t y1 y2')
                fn1 = sp.lambdify((t_sym, y1_sym, y2_sym), parsear_funcion(f1_sys, ("t", "y1", "y2")), 'numpy')
                fn2 = sp.lambdify((t_sym, y1_sym, y2_sym), parsear_funcion(f2_sys, ("t", "y1", "y2")), 'numpy')

                n_pasos = int(round((tf_s - t0_s) / h_s))
                ts = [t0_s]
                y1_eu, y2_eu = [y1_0], [y2_0]
                y1_rk, y2_rk = [y1_0], [y2_0]
                tabla_pasos = []

                tc = t0_s
                ye1, ye2 = y1_0, y2_0
                yr1, yr2 = y1_0, y2_0

                for step in range(1, n_pasos + 1):
                    f1_e = float(fn1(tc, ye1, ye2))
                    f2_e = float(fn2(tc, ye1, ye2))
                    ye1_n = ye1 + h_s * f1_e
                    ye2_n = ye2 + h_s * f2_e

                    k1_1 = float(fn1(tc, yr1, yr2))
                    k1_2 = float(fn2(tc, yr1, yr2))

                    k2_1 = float(fn1(tc + h_s/2, yr1 + (h_s/2)*k1_1, yr2 + (h_s/2)*k1_2))
                    k2_2 = float(fn2(tc + h_s/2, yr1 + (h_s/2)*k1_1, yr2 + (h_s/2)*k1_2))

                    k3_1 = float(fn1(tc + h_s/2, yr1 + (h_s/2)*k2_1, yr2 + (h_s/2)*k2_2))
                    k3_2 = float(fn2(tc + h_s/2, yr1 + (h_s/2)*k2_1, yr2 + (h_s/2)*k2_2))

                    k4_1 = float(fn1(tc + h_s, yr1 + h_s*k3_1, yr2 + h_s*k3_2))
                    k4_2 = float(fn2(tc + h_s, yr1 + h_s*k3_1, yr2 + h_s*k3_2))

                    yr1_n = yr1 + (h_s / 6.0) * (k1_1 + 2*k2_1 + 2*k3_1 + k4_1)
                    yr2_n = yr2 + (h_s / 6.0) * (k1_2 + 2*k2_2 + 2*k3_2 + k4_2)

                    tabla_pasos.append({
                        "Iteración": step,
                        "t": round(tc + h_s, 5),
                        "y₁ (Euler)": round(ye1_n, 6),
                        "y₂ (Euler)": round(ye2_n, 6),
                        "y₁ (RK4)": round(yr1_n, 6),
                        "y₂ (RK4)": round(yr2_n, 6),
                        "k₁ (y₁, y₂)": f"({k1_1:.4f}, {k1_2:.4f})",
                        "k₂ (y₁, y₂)": f"({k2_1:.4f}, {k2_2:.4f})",
                        "k₃ (y₁, y₂)": f"({k3_1:.4f}, {k3_2:.4f})",
                        "k₄ (y₁, y₂)": f"({k4_1:.4f}, {k4_2:.4f})"
                    })

                    tc += h_s
                    ye1, ye2 = ye1_n, ye2_n
                    yr1, yr2 = yr1_n, yr2_n
                    ts.append(tc)
                    y1_eu.append(ye1); y2_eu.append(ye2)
                    y1_rk.append(yr1); y2_rk.append(yr2)

                st.success(f"**En t = {ts[-1]:.4f}:**  RK4 → **y₁ = `{y1_rk[-1]:.6f}`**, **y₂ = `{y2_rk[-1]:.6f}`**  |  Euler → **y₁ = `{y1_eu[-1]:.6f}`**, **y₂ = `{y2_eu[-1]:.6f}`**")
                st.dataframe(pd.DataFrame(tabla_pasos), use_container_width=True)

                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
                if metodo_edo in ["Comparativa (Euler vs RK4)", "Método de Euler"]:
                    ax1.plot(ts, y1_eu, "--o", label="Euler y₁", color="#ff7f0e")
                    ax2.plot(ts, y2_eu, "--o", label="Euler y₂", color="#ff7f0e")
                if metodo_edo in ["Comparativa (Euler vs RK4)", "Runge-Kutta 4to Orden (RK4)"]:
                    ax1.plot(ts, y1_rk, "-s", label="RK4 y₁", color="#1f77b4")
                    ax2.plot(ts, y2_rk, "-s", label="RK4 y₂", color="#1f77b4")

                ax1.set_title("Variable de Estado y₁(t)")
                ax1.set_xlabel("t")
                ax1.set_ylabel("y₁(t)")
                ax1.grid(True, linestyle="--", alpha=0.5)
                ax1.legend()

                ax2.set_title("Variable de Estado y₂(t)")
                ax2.set_xlabel("t")
                ax2.set_ylabel("y₂(t)")
                ax2.grid(True, linestyle="--", alpha=0.5)
                ax2.legend()

                plt.tight_layout()
                st.pyplot(fig)

            except Exception as e:
                st.error(f"Error al resolver el sistema: {e}")