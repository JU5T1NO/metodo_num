import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import lagrange, CubicSpline

# --- FUNCIONES MATEMÁTICAS ---
def polinomio_newton(x_data, y_data):
    n = len(x_data)
    coef = np.zeros([n, n])
    coef[:,0] = y_data
    for j in range(1, n):
        for i in range(n - j):
            coef[i][j] = (coef[i+1][j-1] - coef[i][j-1]) / (x_data[i+j] - x_data[i])
    return coef[0, :] 

def evaluar_newton(coef, x_data, x_eval):
    n = len(coef)
    p = coef[n-1]
    for k in range(1, n):
        p = coef[n-1-k] + (x_eval - x_data[n-1-k]) * p
    return p

# --- INTERFAZ WEB ---
st.set_page_config(page_title="Calculadora de Interpolación", layout="centered")

st.title("📈 Métodos de Interpolación Numérica")
st.markdown("**Desarrollado por:** Justin Mateus Trujillo Solis")

metodo = st.selectbox(
    "Elige el método de interpolación:",
    ("Interpolación de Lagrange", 
     "Diferencias Divididas de Newton", 
     "Método Matricial", 
     "Splines Cúbicos")
)

st.divider()

# --- CARGA DE DATOS ---
st.subheader("Ingreso de Puntos")

# Opción 1: Subir Excel
archivo_excel = st.file_uploader("Opcional: Sube un archivo Excel (.xlsx) con los puntos X e Y en las dos primeras columnas", type=["xlsx", "xls"])
if archivo_excel is not None:
    if st.button("Cargar datos del Excel a la tabla"):
        try:
            df_excel = pd.read_excel(archivo_excel)
            st.session_state.tabla_datos = pd.DataFrame({
                "x_i": df_excel.iloc[:, 0].astype(float),
                "f(x_i)": df_excel.iloc[:, 1].astype(float)
            })
            st.rerun()
        except Exception as e:
            st.error(f"Error al leer el archivo. Asegúrate de que tenga números válidos. Detalle: {e}")

# Crear la estructura de la tabla si no existe
if 'tabla_datos' not in st.session_state:
    st.session_state.tabla_datos = pd.DataFrame({
        "x_i": [1.0, 2.0, 3.0, 4.0],
        "f(x_i)": [1.0, 4.0, 9.0, 16.0]
    })

st.write("Edita los valores manualmente o usa la tabla generada por tu Excel:")
df_editado = st.data_editor(
    st.session_state.tabla_datos,
    num_rows="dynamic",
    use_container_width=True
)

if st.button("Calcular Modelo"):
    st.session_state.calculado = True

# --- LÓGICA PRINCIPAL ---
if st.session_state.get('calculado', False):
    df_limpio = df_editado.dropna()
    x = df_limpio["x_i"].to_numpy()
    y = df_limpio["f(x_i)"].to_numpy()
    
    if len(x) < 2:
        st.error("Error: Se necesitan al menos 2 puntos válidos.")
    else:
        st.success(f"Modelo generado usando: {metodo}")
        
        x_graf = np.linspace(min(x), max(x), 100)
        y_graf = np.zeros_like(x_graf)
        funcion_interp = None 
        
        if metodo == "Interpolación de Lagrange":
            poly_lagrange = lagrange(x, y)
            y_graf = poly_lagrange(x_graf)
            funcion_interp = lambda val: poly_lagrange(val)
            
            st.write("**Polinomio de Lagrange resultante:**")
            st.latex(poly_lagrange)
            
            # Invertimos los coeficientes para mostrarlos de menor a mayor grado (L_0, L_1, L_2...)
            coefs = poly_lagrange.coefficients[::-1]
            df_coef = pd.DataFrame({
                "Variable": [f"L_{i}" for i in range(len(coefs))],
                "Valor": coefs
            })
            st.dataframe(df_coef, hide_index=True)
            
        elif metodo == "Diferencias Divididas de Newton":
            coef_newton = polinomio_newton(x, y)
            y_graf = evaluar_newton(coef_newton, x, x_graf)
            funcion_interp = lambda val: evaluar_newton(coef_newton, x, val)
            
            st.write("**Tabla de Coeficientes de Diferencias Divididas:**")
            df_coef = pd.DataFrame({
                "Variable": [f"b_{i}" for i in range(len(coef_newton))],
                "Valor": coef_newton
            })
            st.dataframe(df_coef, hide_index=True)
            
        elif metodo == "Método Matricial":
            n = len(x)
            X_mat = np.zeros((n, n))
            for i in range(n):
                for j in range(n):
                    X_mat[i, j] = x[i]**j
            try:
                X_inv = np.linalg.inv(X_mat)
                a_coef = np.dot(X_inv, y)
                
                for j in range(n):
                    y_graf += a_coef[j] * (x_graf**j)
                
                funcion_interp = lambda val: sum(a_coef[k] * (val**k) for k in range(n))
                
                st.write("**Matriz X generada:**")
                st.dataframe(X_mat)
                
                st.write("**Coeficientes hallados ($a_0, a_1, \dots, a_n$):**")
                df_coef = pd.DataFrame({
                    "Variable": [f"a_{i}" for i in range(len(a_coef))],
                    "Valor": a_coef
                })
                st.dataframe(df_coef, hide_index=True)
            except np.linalg.LinAlgError:
                st.error("Error: La matriz generada no se puede invertir.")
                
        elif metodo == "Splines Cúbicos":
            indices_ordenados = np.argsort(x)
            x_ord = x[indices_ordenados]
            y_ord = y[indices_ordenados]
            
            try:
                spline = CubicSpline(x_ord, y_ord)
                y_graf = spline(x_graf)
                funcion_interp = lambda val: float(spline(val))
                
                st.write("**Coeficientes de los tramos cúbicos (Columnas = Tramos):**")
                # Modificado a: a para x^3, b para x^2, c para x^1 y d para x^0
                df_coef = pd.DataFrame(spline.c, index=["a_i (x^3)", "b_i (x^2)", "c_i (x^1)", "d_i (x^0)"])
                st.dataframe(df_coef)
            except ValueError as e:
                st.error(f"Error al calcular Splines. Detalle: {e}")

        # --- SECCIÓN DE INTERPOLACIÓN ---
        if funcion_interp is not None:
            st.divider()
            st.subheader("🎯 Interpolar un valor")
            x_eval = st.number_input("Valor de $x$ a interpolar:", value=float(np.mean(x)))
            y_aprox = funcion_interp(x_eval)
            st.metric("Valor Aproximado $f(x)$", f"{y_aprox:.6f}")

            # --- GRÁFICA CON EL PUNTO INTERPOLADO ---
            fig, ax = plt.subplots()
            ax.plot(x_graf, y_graf, label=f'Curva ({metodo})', color='blue')
            ax.scatter(x, y, color='red', label='Datos originales', zorder=5)
            
            # Dibujar el punto específico que el usuario interpoló
            ax.scatter([x_eval], [y_aprox], color='green', s=100, label=f'Interpolar x={x_eval}', zorder=6)
            
            ax.legend()
            ax.grid(True, linestyle='--', alpha=0.6)
            st.pyplot(fig)