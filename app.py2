import csv
import io
from collections import Counter

import pandas as pd
import plotly.express as px
import streamlit as st

ID = "id_estudiante"
NUMERICAS = {
    "asistencia_pct": (0, 100),
    "horas_biblioteca_virtual": (0, None),
    "clics_material_extra": (0, None),
    "nota_corte1": (0, 5),
    "nota_corte2": (0, 5),
    "nota_final": (0, 5),
}
CATEGORICAS = ["facultad", "horario_estudio", "participacion_clase", "uso_tutorias"]
TEXTO = "comentario_retro"
ESPERADAS = {ID, *NUMERICAS, *CATEGORICAS, TEXTO}


def leer_csv(contenido, separador, decimal):
    for codificacion in ("utf-8-sig", "cp1252"):
        try:
            texto = contenido.decode(codificacion)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError("No se pudo leer la codificación del CSV.")
    lector = csv.reader(io.StringIO(texto, newline=""), delimiter=separador, strict=True)
    encabezados = [columna.strip() for columna in next(lector, [])]
    repetidas = [columna for columna, cantidad in Counter(encabezados).items() if cantidad > 1]
    if repetidas:
        raise ValueError("Encabezados repetidos: " + ", ".join(repetidas))
    faltan = ESPERADAS.difference(encabezados)
    sobran = set(encabezados).difference(ESPERADAS)
    if faltan or sobran:
        raise ValueError(f"Columnas faltantes: {', '.join(sorted(faltan)) or 'ninguna'}. "
                         f"Columnas adicionales: {', '.join(sorted(sobran)) or 'ninguna'}.")
    filas = []
    for fila in lector:
        if not fila:
            continue
        if len(fila) != len(encabezados):
            raise ValueError(f"La línea {lector.line_num} tiene {len(fila)} campos. Se esperan 12.")
        filas.append(fila)
    if not filas:
        raise ValueError("El archivo no tiene filas de datos.")
    datos = pd.DataFrame(filas, columns=encabezados, dtype="string")
    invalidos = {}
    for columna in datos:
        datos[columna] = datos[columna].str.strip().replace("", pd.NA)
    for columna in NUMERICAS:
        serie = datos[columna]
        if decimal == ",":
            serie = serie.str.replace(",", ".", regex=False)
        valores = pd.to_numeric(serie, errors="coerce").replace(
            [float("inf"), -float("inf")], pd.NA
        ).astype("Float64")
        invalidos[columna] = int((serie.notna() & valores.isna()).sum())
        datos[columna] = valores
    return datos, invalidos


def mascara_rango(serie, inferior, superior):
    fuera = pd.Series(False, index=serie.index)
    if inferior is not None:
        fuera |= serie.lt(inferior).fillna(False)
    if superior is not None:
        fuera |= serie.gt(superior).fillna(False)
    return fuera


def procesar(original, opciones):
    datos = original.copy()
    if opciones["duplicados"]:
        datos = datos.drop_duplicates()
    duplicadas = len(original) - len(datos)
    reporte = pd.DataFrame(index=datos.columns)
    reporte["Faltantes al importar"] = original.isna().sum()
    reporte["Fuera de rango"] = 0
    reporte["Valores tratados por rango"] = 0
    reporte["Atípicos detectados"] = 0
    reporte["Valores tratados como atípicos"] = 0
    reporte["Imputados"] = 0

    for columna, (inferior, superior) in NUMERICAS.items():
        serie = datos[columna]
        fuera = mascara_rango(serie, inferior, superior)
        reporte.loc[columna, "Fuera de rango"] = int(fuera.sum())
        regla = opciones["rango"]
        if regla == "Marcar como faltante":
            datos[columna] = serie.mask(fuera)
        elif regla == "Limitar al rango":
            datos[columna] = serie.clip(inferior, superior)
        if regla != "Solo reportar":
            reporte.loc[columna, "Valores tratados por rango"] = int(fuera.sum())

    for columna in opciones["atipicos"]:
        serie = datos[columna]
        muestra = serie.dropna()
        if len(muestra) < 4:
            continue
        if opciones["metodo"] == "IQR":
            q1, q3 = muestra.quantile([0.25, 0.75])
            amplitud = q3 - q1
            if amplitud == 0:
                continue
            inferior = q1 - opciones["factor"] * amplitud
            superior = q3 + opciones["factor"] * amplitud
        else:
            inferior, superior = muestra.quantile(
                [opciones["percentil_bajo"] / 100, opciones["percentil_alto"] / 100]
            )
        fuera = mascara_rango(serie, inferior, superior)
        reporte.loc[columna, "Atípicos detectados"] = int(fuera.sum())
        accion = opciones["accion"]
        if accion == "Limitar a los umbrales":
            datos[columna] = serie.clip(inferior, superior)
        elif accion == "Marcar como faltante":
            datos[columna] = serie.mask(fuera)
        if accion != "Solo reportar":
            reporte.loc[columna, "Valores tratados como atípicos"] = int(fuera.sum())

    for columna in opciones["imputar"]:
        serie = datos[columna]
        metodo = opciones["imputacion"]
        if metodo == "Constante":
            valor = opciones["constante"]
            if mascara_rango(pd.Series([valor]), *NUMERICAS[columna]).iat[0]:
                continue
        else:
            valor = serie.median() if metodo == "Mediana" else serie.mean()
        if pd.notna(valor):
            datos[columna] = serie.fillna(valor)
            reporte.loc[columna, "Imputados"] = int(serie.isna().sum())

    for columna in opciones["categorias"]:
        serie = datos[columna]
        moda = serie.mode(dropna=True)
        if not moda.empty:
            datos[columna] = serie.fillna(moda.iloc[0])
            reporte.loc[columna, "Imputados"] = int(serie.isna().sum())

    reporte["Faltantes finales"] = datos.isna().sum()
    return datos, reporte, duplicadas


def controles():
    with st.sidebar:
        st.header("Preparación")
        duplicados = st.checkbox("Eliminar filas completamente duplicadas", value=True)
        rango = st.selectbox("Valores fuera del rango válido",
                             ["Solo reportar", "Marcar como faltante", "Limitar al rango"])
        st.caption("Asistencia 0–100 · Notas 0–5 · Horas y clics ≥ 0")
        atipicos = st.multiselect("Columnas para detectar atípicos", list(NUMERICAS),
                                 default=["horas_biblioteca_virtual", "clics_material_extra"])
        metodo = st.selectbox("Método de detección", ["IQR", "Percentiles"])
        factor = 1.5
        percentil_bajo, percentil_alto = 1, 99
        if metodo == "IQR":
            factor = st.number_input("Multiplicador del IQR", 0.5, 10.0, 1.5, 0.1)
            st.caption("Los límites son Q1 − factor × IQR y Q3 + factor × IQR.")
        else:
            percentil_bajo, percentil_alto = st.slider(
                "Percentiles inferior y superior", 0, 100, (1, 99)
            )
            if percentil_bajo == percentil_alto:
                st.warning("El percentil inferior debe ser menor que el superior.")
                st.stop()
        accion = st.selectbox("Tratamiento de atípicos",
                              ["Solo reportar", "Limitar a los umbrales", "Marcar como faltante"])
        st.caption("Se requieren cuatro observaciones válidas. IQR también requiere un rango intercuartílico positivo.")
        imputar = st.multiselect("Columnas numéricas para imputar", list(NUMERICAS),
                                default=["horas_biblioteca_virtual"])
        imputacion = st.selectbox("Imputación numérica", ["Mediana", "Media", "Constante"])
        constante = 0.0
        if imputacion == "Constante":
            constante = st.number_input("Valor de imputación", value=0.0)
            omitidas = [c for c in imputar
                        if mascara_rango(pd.Series([constante]), *NUMERICAS[c]).iat[0]]
            if omitidas:
                st.warning("Constante fuera de rango. Se omite en " + ", ".join(omitidas))
        categorias = st.multiselect("Columnas categóricas para imputar con la moda", CATEGORICAS)
    return {
        "duplicados": duplicados, "rango": rango, "atipicos": atipicos, "metodo": metodo,
        "factor": factor, "percentil_bajo": percentil_bajo, "percentil_alto": percentil_alto,
        "accion": accion, "imputar": imputar, "imputacion": imputacion,
        "constante": constante, "categorias": categorias,
    }


def mostrar_eda(datos):
    izquierda, derecha = st.columns(2)
    variable = izquierda.selectbox("Variable numérica", list(NUMERICAS), index=5)
    grupo = derecha.selectbox("Agrupar o colorear por", ["Sin grupo", *CATEGORICAS])
    color = None if grupo == "Sin grupo" else grupo
    datos_grafico = datos.copy()
    if color:
        datos_grafico[color] = datos_grafico[color].fillna("(Faltante)")
    tipo = st.selectbox("Gráfica",
                        ["Histograma", "Caja", "Dispersión", "Correlación", "Frecuencias"])
    if tipo == "Frecuencias":
        categoria = st.selectbox("Variable categórica", CATEGORICAS)
        conteos = datos[categoria].fillna("(Faltante)").value_counts().rename_axis(categoria)
        figura = px.bar(conteos.reset_index(name="Registros"), x=categoria, y="Registros")
    elif tipo == "Correlación":
        columnas = st.multiselect("Variables para correlacionar", list(NUMERICAS), default=list(NUMERICAS))
        if len(columnas) < 2:
            st.info("Elige al menos dos variables.")
            return
        matriz = datos[columnas].astype(float).corr(min_periods=3)
        if matriz.isna().all().all():
            st.info("Se necesitan al menos tres pares válidos y variación para calcular correlaciones.")
            return
        figura = px.imshow(matriz, zmin=-1, zmax=1, aspect="auto", text_auto=".2f",
                           color_continuous_scale="RdBu_r", title="Correlación de Pearson")
    else:
        ejes = [variable]
        if tipo == "Dispersión":
            eje_x = st.selectbox("Variable del eje X", list(NUMERICAS))
            ejes.append(eje_x)
        grafico = datos_grafico.dropna(subset=list(dict.fromkeys(ejes)))
        if grafico.empty:
            st.info("Esta selección no tiene registros válidos para graficar.")
            return
        if tipo == "Histograma":
            intervalos = st.slider("Número de intervalos", 5, 50, 20)
            figura = px.histogram(grafico, x=variable, color=color, nbins=intervalos, barmode="overlay",
                                  opacity=0.7, labels={"count": "Registros"})
            figura.update_yaxes(title="Registros")
        elif tipo == "Caja":
            figura = px.box(grafico, x=color, y=variable, color=color, points="outliers")
        else:
            figura = px.scatter(grafico, x=eje_x, y=variable, color=color, opacity=0.7)
        st.caption(f"Registros incluidos en la gráfica: {len(grafico)} de {len(datos)}.")
    st.plotly_chart(figura, use_container_width=True)


def mostrar_tendencias(datos):
    st.caption("El archivo registra tres momentos de evaluación: corte 1, corte 2 y nota final.")
    grupo = st.selectbox("Desglose", ["Total", *CATEGORICAS])
    medida = st.selectbox("Estadístico", ["Mediana", "Media"])
    etapas = ["nota_corte1", "nota_corte2", "nota_final"]
    etiquetas = {"nota_corte1": "Corte 1", "nota_corte2": "Corte 2", "nota_final": "Nota final"}
    pareados = st.checkbox("Usar solo estudiantes con las tres notas", value=True)
    base = datos.dropna(subset=etapas).copy() if pareados else datos.copy()
    if grupo == "Total":
        base[grupo] = "Todos los registros"
    else:
        base[grupo] = base[grupo].fillna("(Faltante)")
    largo = base.melt(id_vars=[grupo], value_vars=etapas, var_name="Evaluación", value_name="Nota")
    largo = largo.dropna(subset=["Nota"])
    if largo.empty:
        st.info("No hay notas válidas para esta selección.")
        return
    resumen = largo.groupby([grupo, "Evaluación"])["Nota"].agg(
        Nota="median" if medida == "Mediana" else "mean", Registros="count"
    ).reset_index()
    resumen["Evaluación"] = pd.Categorical(
        resumen["Evaluación"].map(etiquetas), categories=list(etiquetas.values()), ordered=True
    )
    figura = px.line(resumen.sort_values("Evaluación"), x="Evaluación", y="Nota",
                     color=grupo, markers=True, hover_data=["Registros"],
                     category_orders={"Evaluación": list(etiquetas.values())})
    st.plotly_chart(figura, use_container_width=True)


def main():
    st.set_page_config(page_title="Preparación y EDA académico", layout="wide")
    st.title("Preparación y EDA académico")
    archivo = st.file_uploader("Selecciona o arrastra un CSV con la estructura de experto.csv", type="csv")
    if archivo is None:
        return
    with st.expander("Formato del CSV"):
        separador = st.selectbox("Separador de columnas", [",", ";", "\t"],
                                 format_func={",": "Coma", ";": "Punto y coma", "\t": "Tabulación"}.get)
        decimal = st.selectbox("Separador decimal", [".", ","])
    try:
        original, invalidos = leer_csv(archivo.getvalue(), separador, decimal)
    except (ValueError, csv.Error) as error:
        st.error(str(error))
        return
    opciones = controles()
    procesado, reporte, duplicadas = procesar(original, opciones)
    reporte.insert(0, "Numéricos no válidos al importar", pd.Series(invalidos).reindex(reporte.index, fill_value=0))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Filas cargadas", len(original))
    c2.metric("Columnas", len(original.columns))
    c3.metric("Filas procesadas", len(procesado))
    c4.metric("Faltantes finales", int(procesado.isna().sum().sum()))

    calidad, exploracion, tendencias, exportacion = st.tabs(
        ["Calidad y cambios", "EDA y gráficas", "Tendencias", "Datos y descarga"]
    )
    fuente = st.sidebar.selectbox("Datos para el EDA y las tendencias", ["Procesados", "Importados"])
    vista = procesado if fuente == "Procesados" else original
    with calidad:
        st.caption("Orden de tratamiento: duplicados exactos, rangos, atípicos e imputación.")
        ids = procesado[ID].dropna()
        st.write(f"Filas duplicadas eliminadas: {duplicadas}. "
                 f"Filas con ID compartido en el resultado: {int(ids.duplicated(keep=False).sum())}.")
        st.dataframe(reporte, use_container_width=True)
    with exploracion:
        st.subheader("Estadísticas descriptivas")
        st.dataframe(vista[list(NUMERICAS)].describe().T.round(2), use_container_width=True)
        mostrar_eda(vista)
    with tendencias:
        mostrar_tendencias(vista)
    with exportacion:
        columnas = st.multiselect("Columnas de vista previa", list(vista.columns),
                                 default=[c for c in vista.columns if c not in (ID, TEXTO)])
        if columnas:
            st.dataframe(vista[columnas], hide_index=True, use_container_width=True)
        st.download_button("Descargar CSV procesado completo",
                           procesado.to_csv(index=False).encode("utf-8-sig"),
                           "experto_procesado.csv", "text/csv")


if __name__ == "__main__":
    main()
