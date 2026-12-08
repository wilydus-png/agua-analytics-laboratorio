from pathlib import Path
import hashlib
import gzip
import pickle
import os
import tempfile
import sklearn
from joblib import Parallel, delayed
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title='Agua Analytics | Laboratorio 2', layout='wide')
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

MODELOS = ['Ingenuo estacional', 'Ridge calendario', 'Gradient Boosting']

def filtrar_fechas_pronostico(idx, clave):
    """Seleccionar días calendario inclusivos sin modificar la validación."""
    idx = pd.DatetimeIndex(idx)
    inicio, fin = idx.min().date(), idx.max().date()
    a, b = st.columns([1, 2])
    modo = a.selectbox('Período a consultar', ['Todo el horizonte', 'Fecha concreta', 'Intervalo de fechas'], key=clave+'_modo')
    if modo == 'Fecha concreta':
        desde = hasta = b.date_input('Fecha de predicción', value=inicio, min_value=inicio, max_value=fin, key=clave+'_dia')
    elif modo == 'Intervalo de fechas':
        fechas = b.date_input('Desde / hasta', value=(inicio, fin), min_value=inicio, max_value=fin, key=clave+'_rango')
        if len(fechas) != 2:
            st.info('Seleccione también la fecha final del intervalo.'); st.stop()
        desde, hasta = fechas
    else:
        desde, hasta = inicio, fin
    seleccion = idx[(idx >= pd.Timestamp(desde)) & (idx < pd.Timestamp(hasta)+pd.Timedelta(days=1))]
    st.caption(f'Consulta: {desde:%d/%m/%Y} – {hasta:%d/%m/%Y}. El modelo ganador y su error corresponden al horizonte original completo; este filtro no reentrena ni reevalúa los modelos.')
    return seleccion, (hasta-desde).days+1

def agrupar_visualizacion(matriz, agrupacion):
    """Sumar pronósticos existentes sin entrenar de nuevo; preservar faltantes."""
    if agrupacion == 'Original':
        return matriz.copy()
    idx = pd.DatetimeIndex(matriz.index)
    if agrupacion == 'Diaria':
        claves = idx.normalize()
    elif agrupacion == 'Semanal':
        claves = idx.to_period('W-SUN').start_time
    elif agrupacion == 'Mensual':
        claves = idx.to_period('M').start_time
    else:
        return matriz.copy()
    grupos = matriz.groupby(claves)
    out = grupos.sum(min_count=1).where(grupos.count().eq(grupos.size(), axis=0))
    out.index.name = 'Fecha'
    return out


def serie_consumo(h, ids, frecuencia='Diaria'):
    """Total de cohorte fija; un período incompleto queda NaN, nunca cero."""
    ids=list(ids)
    if not ids: raise ValueError('Seleccione al menos un contador.')
    x=h[h.contador.isin(ids)].copy()
    if x.empty: raise ValueError('Sin registros.')
    # Ventana común de observación de los medidores seleccionados.
    limites=x.groupby('contador').fecha_hora.agg(['min','max'])
    ini=limites['min'].max(); fin=limites['max'].min()
    if frecuencia=='Diaria':
        ini=ini.ceil('D'); fin=fin.normalize() if fin.hour==23 else fin.normalize()-pd.Timedelta(days=1)
        x['periodo']=x.fecha_hora.dt.normalize(); freq='D'; esperado=24*len(ids)
    else:
        x['periodo']=x.fecha_hora; freq='h'; esperado=len(ids)
    g=x.groupby('periodo').consumo_hora.agg(['sum','count','size'])
    s=g['sum'].where(g['count'].eq(esperado)&g['size'].eq(esperado))
    return s.reindex(pd.date_range(ini,fin,freq=freq)).rename('consumo')

def atributos(idx, origen, horario):
    dias=(idx-origen).total_seconds().to_numpy()/86400
    dow=idx.dayofweek.to_numpy(); hora=idx.hour.to_numpy()
    columnas=[dias/365, np.sin(2*np.pi*dias/365.25), np.cos(2*np.pi*dias/365.25)]
    columnas += [(dow==i).astype(float) for i in range(7)]
    if horario:
        columnas += [(hora==i).astype(float) for i in range(24)]
        columnas += [np.sin(2*np.pi*hora/24),np.cos(2*np.pi*hora/24),((dow>=5)*np.sin(2*np.pi*hora/24))]
    return np.column_stack(columnas)

def pronosticar(train, futuro, frecuencia):
    horario=frecuencia=='Horaria'; periodo=168 if horario else 7
    valid=train.dropna()
    if len(valid)<max(28,periodo): raise ValueError('Historial válido insuficiente para entrenar los tres modelos.')
    # Baseline semanal: repetir último valor observado de la misma fase semanal.
    fase=lambda ix: ix.dayofweek*24+ix.hour if horario else ix.dayofweek
    ultimos=valid.groupby(fase(valid.index)).last()
    base=np.array([ultimos.get(k,valid.median()) for k in fase(futuro)])
    x=atributos(valid.index,train.index[0],horario); xf=atributos(futuro,train.index[0],horario)
    ridge=make_pipeline(StandardScaler(),Ridge(alpha=10))
    gb=HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=15,min_samples_leaf=10,l2_regularization=2,random_state=42)
    with threadpool_limits(limits=2):
        ridge.fit(x,valid.values); gb.fit(x,valid.values)
        a=ridge.predict(xf); b=gb.predict(xf)
    return pd.DataFrame(dict(zip(MODELOS,[np.maximum(base,0),np.maximum(a,0),np.maximum(b,0)])),index=futuro)

def evaluar(s, horizonte, frecuencia, max_ventanas=3):
    """Validación de origen rodante, bloques no solapados; mismo soporte para todos."""
    periodo=168 if frecuencia=='Horaria' else 7
    minimo=max(56,periodo*4); n=len(s); partes=[]; detalle=[]
    for k in range(max_ventanas,0,-1):
        corte=n-k*horizonte
        if corte<minimo: continue
        train=s.iloc[:corte]; test=s.iloc[corte:corte+horizonte]
        if train.notna().sum()<max(28,periodo) or not test.notna().any(): continue
        pred=pronosticar(train,test.index,frecuencia); pred['Real']=test; pred['ventana']=k
        partes.append(pred)
        detalle.append({'entrenamiento_hasta':train.index[-1],'prueba_desde':test.index[0],'prueba_hasta':test.index[-1],'observaciones_validas':int(test.notna().sum()),'observaciones_esperadas':len(test)})
    if not partes: raise ValueError('No hay historia suficiente para evaluar este horizonte sin fuga de información.')
    todo=pd.concat(partes); ok=todo.dropna(subset=['Real']); filas=[]
    den=ok.Real.abs().sum()
    for m in MODELOS:
        err=ok[m]-ok.Real
        filas.append({'Modelo':m,'MAE':err.abs().mean(),'RMSE':np.sqrt((err**2).mean()),'WAPE (%)':100*err.abs().sum()/den if den>0 else np.nan,'Sesgo':err.mean()})
    met=pd.DataFrame(filas); criterio='WAPE (%)' if den>0 else 'MAE'; met=met.sort_values([criterio,'MAE','Modelo']).reset_index(drop=True)
    return met,todo,pd.DataFrame(detalle),criterio

def futuro_modelos(s,horizonte,frecuencia):
    paso=pd.Timedelta(days=1) if frecuencia=='Diaria' else pd.Timedelta(hours=1)
    idx=pd.date_range(s.index[-1]+paso,periods=horizonte,freq='D' if frecuencia=='Diaria' else 'h')
    return pronosticar(s,idx,frecuencia)


def archivo_resultado(tipo, *partes):
    clave=hashlib.sha256(repr(partes).encode()).hexdigest()
    return CACHE_DIR/f'{tipo}_{clave}.pkl.gz'

def leer_resultado(path):
    # Solo archivos locales producidos por esta aplicación. No importar cachés ajenas.
    try:
        with gzip.open(path,'rb') as f: return pickle.load(f)
    except (OSError, EOFError, pickle.UnpicklingError, ValueError, ImportError, AttributeError):
        return None

def guardar_resultado(path, resultado):
    tmp=None
    try:
        path.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
            tmp=Path(f.name)
        with gzip.open(tmp,'wb',compresslevel=3) as f: pickle.dump(resultado,f,protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp,path)
    except OSError as exc:
        st.warning(f'No se pudo guardar el resultado en disco: {exc}')
    finally:
        if tmp is not None and tmp.exists(): tmp.unlink()

def calcular_competencia_serie(s, frecuencia, horizonte):
    """Cálculo puro: se puede ejecutar en procesos separados sin usar Streamlit."""
    pred=futuro_modelos(s,horizonte,frecuencia)
    try:
        met,val,vent,criterio=evaluar(s,horizonte,frecuencia)
    except ValueError:
        met=pd.DataFrame(); val=pd.DataFrame(); vent=pd.DataFrame(); criterio=None
    return (s,met,val,vent,criterio,pred)


def tarea_competencia(i, serie, frecuencia, horizonte):
    try:
        return i, calcular_competencia_serie(serie,frecuencia,horizonte), None
    except ValueError as exc:
        return i, None, str(exc)


def competencia_guardada(h, ids_pred, frecuencia, horizonte):
    path=archivo_resultado('entidad',tuple(sorted(ids_pred)),frecuencia,horizonte)
    previo=leer_resultado(path)
    if previo is not None: return previo
    resultado=calcular_competencia_serie(serie_consumo(h,ids_pred,frecuencia),frecuencia,horizonte)
    guardar_resultado(path,resultado)
    return resultado


def consolidar(h,fre,avance=lambda i,n:None,dias=7):
    n=dias*(24 if fre=='Horaria' else 1)
    salidas=[]; puntajes=[]; errores=[]; pruebas={}
    tareas=[(niv,ent,g) for niv,col in [('Contador','contador'),('Zona','zona')] for ent,g in h.groupby(col)]
    rutas={}; resultados={}; pendientes={}; hechos=0
    # Recuperar primero los resultados ya guardados (incluidos los de V8/V9).
    # Preparar solo el grupo de cada entidad evita filtrar toda la base 102 veces.
    for i,(niv,ent,g) in enumerate(tareas):
        ids_ent=tuple(sorted(g.contador.unique()))
        path=archivo_resultado('entidad',ids_ent,fre,n); rutas[i]=path
        previo=leer_resultado(path)
        if previo is not None:
            resultados[i]=(previo,None); hechos+=1; avance(hechos,len(tareas))
        else:
            try: pendientes[i]=serie_consumo(g,ids_ent,fre)
            except ValueError as exc:
                resultados[i]=(None,str(exc)); hechos+=1; avance(hechos,len(tareas))
    def recibir(i, resultado, error):
        nonlocal hechos
        if i in resultados: return
        if resultado is not None: guardar_resultado(rutas[i],resultado)
        resultados[i]=(resultado,error); hechos+=1; avance(hechos,len(tareas))
    # Procesos independientes: los modelos conservan sus parámetros y semillas.
    # Limitar a cuatro trabajadores, dos hilos internos por modelo, para evitar saturar el equipo.
    cpu=os.cpu_count() or 2
    trabajadores=min(4,max(1,cpu//2),max(1,len(pendientes))) if fre=='Horaria' else 1
    if trabajadores>1:
        try:
            with Parallel(n_jobs=trabajadores,backend='loky',return_as='generator_unordered',pre_dispatch='2*n_jobs',batch_size=1) as pool:
                for i,resultado,error in pool(delayed(tarea_competencia)(i,serie,fre,n) for i,serie in pendientes.items()):
                    recibir(i,resultado,error)
        except Exception as exc:
            st.caption(f'Procesamiento paralelo no disponible ({type(exc).__name__}); se continúa en modo secuencial sin repetir los resultados terminados.')
    # También funciona en equipos con pocos recursos o versiones anteriores de joblib.
    for i,serie in pendientes.items():
        if i not in resultados: recibir(*tarea_competencia(i,serie,fre,n))
    for i,(niv,ent,g) in enumerate(tareas):
        try:
            resultado,error=resultados[i]
            if error is not None: raise ValueError(error)
            serie,mm,v,vv,cc,ff=resultado
            if mm.empty: raise ValueError("Sin validación completa del horizonte; consulte las tres proyecciones en Detalle individual, sin ganador confirmado.")
            ff=ff.copy(); mm=mm.copy(); win=mm.iloc[0].Modelo
            ff['Seleccionado']=ff[win]; ff['Modelo ganador']=win; ff['Nivel']=niv; ff['Entidad']=ent; ff['Zona']=g.zona.iloc[0]; ff['Frecuencia']=fre; ff.index.name='Fecha'; salidas.append(ff.reset_index())
            mm['Nivel']=niv; mm['Entidad']=ent; mm['Zona']=g.zona.iloc[0]; mm['Frecuencia']=fre; mm['Ganador']=mm.Modelo.eq(win); mm['Criterio']=cc; mm['Ventanas']=len(vv); mm['Validos prueba']=vv.observaciones_validas.sum(); puntajes.append(mm)
            pruebas[niv,ent]=v[['Real',win]].rename(columns={win:'Pred'})
        except ValueError as exc: errores.append({'Entidad':ent,'Frecuencia':fre,'Motivo':str(exc)})
    compar=[]
    for zona,g in h.groupby('zona'):
        ids=g.contador.unique()
        if ('Zona',zona) not in pruebas or any(('Contador',m) not in pruebas for m in ids): continue
        z=pruebas['Zona',zona].rename(columns={'Pred':'Directa'})
        b=pd.concat([pruebas['Contador',m]['Pred'] for m in ids],axis=1).sum(axis=1,min_count=len(ids)).rename('Bottom-up')
        q=z.join(b).dropna(); den=q.Real.abs().sum()
        if q.empty: continue
        for metodo in ['Directa','Bottom-up']:
            e=(q[metodo]-q.Real).abs(); compar.append({'Zona':zona,'Método':metodo,'Períodos comunes':len(q),'MAE':e.mean(),'WAPE (%)':100*e.sum()/den if den>0 else np.nan})
    return (pd.concat(salidas,ignore_index=True) if salidas else pd.DataFrame(),pd.concat(puntajes,ignore_index=True) if puntajes else pd.DataFrame(),pd.DataFrame(compar),errores)

COLORES={'0':'#16a34a','130':'#d97706','131':'#dc2626','Sin código':'#64748b'}
ORDEN=['Sin código','0','130','131']
DIAS=['Lunes','Martes','Miércoles','Jueves','Viernes','Sábado','Domingo']
@st.cache_data
def cargar(path, huella=None):
    h=pd.read_csv(path,parse_dates=['fecha_hora']).sort_values(['contador','fecha_hora'])
    h['fecha']=h.fecha_hora.dt.normalize()
    h['estado']=h.codigo_alarma_dia.map(lambda x: str(int(x)) if pd.notna(x) else 'Sin código')
    h['cero']=h.consumo_hora.eq(0)
    h['positivo']=h.consumo_hora.gt(0)
    d=h.groupby(['contador','fecha'],as_index=False).agg(zona=('zona','first'),estado=('estado','first'),estados=('estado','nunique'),horas=('consumo_hora','count'),filas=('consumo_hora','size'),horas_distintas=('fecha_hora','nunique'),consumo=('consumo_hora',lambda s:s.sum(min_count=1)),ceros=('cero','sum'),promedio=('consumo_hora','mean'),minimo=('consumo_hora','min'))
    d['completo']=d.horas.eq(24)&d.filas.eq(24)&d.horas_distintas.eq(24)
    d['total_completo']=d.consumo.where(d.completo)
    d['pct_cero']=100*d.ceros/d.horas.replace(0,np.nan)
    d['anterior']=d.groupby('contador').estado.shift()
    d['salto']=d.groupby('contador').fecha.diff().dt.days
    d['inicio']=d.estado.ne(d.anterior)|d.salto.ne(1)
    d['episodio']=d.groupby('contador').inicio.cumsum()
    d['activacion']=d.inicio&d.salto.eq(1)
    d['dia_semana']=d.fecha.dt.dayofweek.map(dict(enumerate(DIAS)))
    d['mes']=d.fecha.dt.to_period('M').astype(str)
    # Racha previa: exige días completos y consecutivos con 24 ceros.
    rachas=[]
    for _,g in d.groupby('contador',sort=False):
        r=0
        for row in g.itertuples():
            if row.salto!=1:r=0
            rachas.append(r)
            r=r+1 if row.completo and row.ceros==24 else 0
    d['dias_cero_previos']=rachas
    for k in [1,2,3,7,14,30]:
        fecha_previa=d.groupby('contador').fecha.shift(k)
        d[f'consumo_d{k}']=d.groupby('contador').total_completo.shift(k).where((d.fecha-fecha_previa).dt.days.eq(k))
    d['dia_desde_inicio']=(d.fecha-d.groupby('contador').fecha.transform('min')).dt.days
    ep=d.groupby(['contador','episodio'],as_index=False).agg(zona=('zona','first'),estado=('estado','first'),inicio=('fecha','min'),fin=('fecha','max'),duracion=('fecha','size'),activacion=('activacion','first'),previo=('anterior','first'))
    ep['fin_observado']=ep.groupby('contador').inicio.shift(-1).sub(ep.fin).dt.days.eq(1)
    pos=h.consumo_hora.gt(0)
    corte=(~pos)|h.groupby('contador').fecha_hora.diff().ne(pd.Timedelta(hours=1))
    h['racha_positiva']=pos.groupby(corte.cumsum()).cumsum()
    d=d.merge(h.groupby(['contador','fecha']).racha_positiva.last().rename('racha_fin').reset_index(),on=['contador','fecha'])
    for col in ['minimo','promedio','racha_fin','completo']:
        d[col+'_previo']=d.groupby('contador')[col].shift().where(d.salto.eq(1))
    d['referencia']=d['minimo'].where(d.completo & d.estado.eq('Sin código') & d.minimo.gt(0))
    d['historico']=d.groupby('contador').referencia.transform(lambda x:x.shift().rolling(30,min_periods=5).median())
    d['factor']=d.minimo/d.historico
    return h,d,ep


# Las variables históricas se calculan antes de aplicar filtros.
ruta=Path(__file__).resolve().parent/'consumo_agua_horario_simulado.csv'
if not ruta.exists():
    st.error('Coloque el CSV junto al programa.'); st.stop()
# Identidad de contenido y metodología: no reutilizar resultados obsoletos.
def huella_archivo(path):
    digest=hashlib.sha256()
    with open(path,'rb') as f:
        for bloque in iter(lambda:f.read(1024*1024),b''): digest.update(bloque)
    return digest.hexdigest()

HUELLA=huella_archivo(ruta)
# V10 cambia la ejecución, no la metodología: conserva la huella de V8/V9.
# Si se modifica la metodología de cálculo, debe actualizarse esta huella.
HUELLA_METODOLOGIA='1fd5ed1992d4dfef0e084824736e9f84326a13c0efb3102469f98e40137a4905'
VERSION=hashlib.sha256((HUELLA_METODOLOGIA+pd.__version__+np.__version__+sklearn.__version__).encode()).hexdigest()
CACHE_DIR=ruta.parent/'resultados_agua_v8'/HUELLA/VERSION
h,d,ep=cargar(str(ruta),HUELLA)
# Evidencia de los 30 días calendario previos; no imputar faltantes.
for col,mask in [('incompleto',~d.completo),('positivo_dia',d.promedio.notna() & d.consumo.gt(0)),('cero_completo',d.completo & d.ceros.eq(24))]:
    d[col]=mask.astype(int)
    d[col+'_30']=d.groupby('contador')[col].transform(lambda x:x.shift().rolling(30,min_periods=1).sum())
# Racha alternativa: días observados sin positivo, no equivalentes a cero comprobado.
r=[]
for _,g in d.groupby('contador',sort=False):
    n=0
    for row in g.itertuples():
        if row.salto!=1:n=0
        r.append(n)
        n=0 if row.positivo_dia else n+1
d['dias_sin_positivo_observado']=r
st.sidebar.title('AGUA ANALYTICS')
st.sidebar.caption('Consumo · Alarmas · Pronósticos')
pagina=st.sidebar.radio('Ruta de exposición',['1. Panorama general','2. Análisis de alarmas','3. Predicción de consumo','4. Conclusiones y escenarios'])
zonas=st.sidebar.multiselect('Zona',sorted(h.zona.unique()),default=sorted(h.zona.unique()))
medidores=sorted(h.loc[h.zona.isin(zonas),'contador'].unique())
seleccion=st.sidebar.multiselect('Contadores (vacío = todos)',medidores)
fechas=st.sidebar.date_input('Período', (d.fecha.min().date(),d.fecha.max().date()),min_value=d.fecha.min().date(),max_value=d.fecha.max().date())
if len(fechas)!=2: st.stop()
ini,fin_fecha=map(pd.Timestamp,fechas)
ids=seleccion or medidores
D=d[d.zona.isin(zonas)&d.contador.isin(ids)&d.fecha.between(ini,fin_fecha)].copy()
H=h[h.zona.isin(zonas)&h.contador.isin(ids)&h.fecha.between(ini,fin_fecha)].copy()
A=D[D.activacion & D.estado.ne('Sin código')].copy()
F=D[D.salto.eq(1)&D.estado.eq('Sin código')&D.anterior.isin(['130','131','0'])].copy()
st.sidebar.caption('Predicciones: almacenamiento local en resultados_agua_v8. No cargue archivos de caché de terceros.')
st.sidebar.caption('Los filtros de fecha y contador se aplican a la exploración de alarmas. Las páginas de predicción usan el historial completo y sus propios selectores.')
st.title(pagina)
vista_alarmas=st.radio("Análisis",["Activación y evidencias","Desactivación y explorador"],horizontal=True) if pagina.startswith("2") else None
if D.empty and pagina[0] in '12': st.warning('No hay datos para estos filtros.'); st.stop()
def pct(n,den):return f'{100*n/den:.2f} %' if den else 'No evaluable'
def metrics(pares):
    for c,(l,v) in zip(st.columns(len(pares)),pares):c.metric(l,v)
def graf(fig):
    fig.update_layout(template='plotly_white',height=390,margin=dict(l=20,r=20,t=65,b=25),legend_title_text='')
    st.plotly_chart(fig,use_container_width=True)
def tabla(t):st.dataframe(t,use_container_width=True)
def barras(t,x,y,titulo,color=None):
    graf(px.bar(t,x=x,y=y,color=color,color_discrete_map=COLORES,title=titulo,text_auto=True))
def historial_y_pronostico(h, ids, pred, fre, agr, corte, clave):
    """Historial de la misma cohorte que el pronóstico; no altera los modelos."""
    st.markdown('#### Consumo histórico observado')
    a,b=st.columns([1,1])
    periodo=a.selectbox('Historial a mostrar',['Últimos 7 días','Últimos 30 días','Últimos 90 días','Todo el historial'],index=1,key=clave+'_hist')
    opciones=['Original','Diaria','Semanal','Mensual'] if fre=='Horaria' else ['Original','Semanal','Mensual']
    vista=b.selectbox('Agrupación del historial',opciones,index=opciones.index(agr),format_func=lambda v:fre if v=='Original' else v,key=clave+'_histagr')
    # Historial diario completo para indicadores, incluso en frecuencia horaria.
    diario=serie_consumo(h,ids,'Diaria')
    ultimo=diario.index.max()
    positivos=diario[diario.gt(0)]
    # Último positivo observado en mediciones horarias, incluso en días incompletos.
    raw=h[h.contador.isin(ids)]
    last=raw.loc[raw.consumo_hora.gt(0),'fecha_hora'].max()
    racha=0
    for v in diario.iloc[::-1]:
        if pd.isna(v) or v!=0: break
        racha+=1
    dias_hist={'Últimos 7 días':7,'Últimos 30 días':30,'Últimos 90 días':90}.get(periodo)
    desde=ultimo-pd.Timedelta(days=dias_hist-1) if dias_hist else diario.index.min()
    dh=diario.loc[diario.index>=desde]
    raw_v=raw[raw.fecha_hora.ge(desde)&raw.fecha_hora.lt(ultimo+pd.Timedelta(days=1))]
    esperadas=len(dh)*24*len(ids)
    faltantes=100*(1-raw_v.consumo_hora.count()/esperadas) if esperadas else np.nan
    metrics([('Último consumo positivo observado',last.strftime('%d/%m/%Y') if pd.notna(last) else 'No observado'),('Días finales con cero comprobado',racha),('Promedio diario histórico',f'{dh.mean():,.2f}' if dh.notna().any() else 'Sin datos'),('Mediciones faltantes (historial)',f'{faltantes:.2f} %' if pd.notna(faltantes) else 'Sin datos')])
    hist=serie_consumo(h,ids,fre) if fre=='Horaria' else diario
    hist=hist.loc[hist.index>=desde]
    hv=agrupar_visualizacion(hist.to_frame('Consumo real'),vista)
    fv=agrupar_visualizacion(pred,agr)
    # Etiquetas de grupos se limitan al inicio observado de cada segmento,
    # evitando que una semana/mes parcial futuro aparezca antes del corte.
    if not hv.empty: hv.index=hv.index.where(hv.index>=hist.index.min(),hist.index.min())
    if not fv.empty: fv.index=fv.index.where(fv.index>=pred.index.min(),pred.index.min())
    fig=go.Figure()
    fig.add_scatter(x=hv.index,y=hv.iloc[:,0],name='Consumo histórico real',mode='lines+markers' if len(hv)<=90 else 'lines',line=dict(color='#2563eb'),connectgaps=False)
    if len(ids)==1 and st.checkbox('Mostrar activaciones de alarmas en el historial',key=clave+'_alarmas'):
        estados=raw.sort_values('fecha_hora').groupby('fecha').estado.first()
        activ=estados[estados.ne(estados.shift()) & estados.index.to_series().diff().eq(pd.Timedelta(days=1)) & estados.isin(['0','130','131'])]
        for fecha,cod in activ.loc[activ.index>=desde].items():
            fig.add_vline(x=fecha.timestamp()*1000,line_color=COLORES[cod],line_dash='dot',opacity=.5)
        st.caption('Activaciones: verde = 0; naranja = 130; rojo = 131.')
    fig.update_layout(title='Consumo real histórico',xaxis_title='Fecha histórica',yaxis_title='Consumo (unidad no documentada)',hovermode='x unified')
    fig.update_xaxes(range=[hist.index.min(),hist.index.max()+pd.Timedelta(hours=1 if fre=='Horaria' else 24)],rangeslider_visible=False)
    fig.update_yaxes(rangemode='tozero')
    graf(fig)
    st.caption('Datos reales. Los faltantes quedan como huecos; los ceros son mediciones válidas. Los indicadores de último positivo y racha final consideran todo el historial disponible.')
    st.markdown('#### Consumo futuro previsto')
    futuro=go.Figure()
    colores=['#d97706','#059669','#9333ea']
    for i,col in enumerate(fv.columns):
        futuro.add_scatter(x=fv.index,y=fv[col],name=f'Pronóstico · {col}',mode='lines+markers' if len(fv)<=90 else 'lines',line=dict(color=colores[i%len(colores)],dash='dash'),connectgaps=False)
    futuro.update_layout(title='Pronóstico del período seleccionado',xaxis_title='Fecha de predicción',yaxis_title='Consumo (unidad no documentada)',hovermode='x unified')
    futuro.update_xaxes(rangeslider_visible=False)
    futuro.update_yaxes(rangemode='tozero')
    graf(futuro)
    st.caption('Pronósticos del intervalo seleccionado, no mediciones reales. La agrupación futura responde al filtro principal; semanas y meses extremos pueden ser parciales.')
    if racha and pred.shape[1]==1 and pred.iloc[:,0].notna().all() and pred.iloc[:,0].eq(0).all():
        st.info(f'El pronóstico seleccionado es cero y la serie histórica termina con {racha} días completos consecutivos de consumo cero. Esto ayuda a interpretar el resultado, pero no garantiza que la inactividad continúe.')

if pagina.startswith('1'):
    st.markdown('**Pregunta de investigación:** ¿Qué condiciones de tiempo y consumo explican los códigos de alarma?')
    metrics([('Registros horarios',len(H)),('Contadores',H.contador.nunique()),('Contador-días',len(D)),('Activaciones',len(A))])
    t=H.groupby('estado').agg(registros=('consumo_hora','size'),validos=('consumo_hora','count'),ceros=('cero','sum'),promedio=('consumo_hora','mean')).reset_index();t['porcentaje_cero']=100*t.ceros/t.validos.replace(0,np.nan)
    with st.expander('Verificación de la estructura horaria del CSV', expanded=True):
        g=H.groupby('contador').fecha_hora.agg(['min','max','size'])
        duplicados=int(H.duplicated(['contador','fecha_hora']).sum())
        fuera=int(H.fecha_hora.ne(H.fecha_hora.dt.floor('h')).sum())
        esperadas=int(((g['max']-g['min']).dt.total_seconds()/3600+1).sum())
        ausentes=esperadas-len(H.drop_duplicates(['contador','fecha_hora']))
        metrics([('Duplicados contador-hora',duplicados),('Fechas fuera de hora exacta',fuera),('Horas sin fila',ausentes),('Consumos faltantes',int(H.consumo_hora.isna().sum()))])
        st.caption('Horas esperadas entre la primera y última medición de cada contador dentro del filtro. Una fila con consumo faltante no equivale a cero.')
        if not (duplicados or fuera or ausentes):
            st.success('Estructura horaria regular: una fila por contador y hora dentro de su intervalo observado.')
        else:
            st.warning('Se detectaron irregularidades temporales; revise el CSV antes de interpretar las predicciones.')
        med=st.selectbox('Contador para comprobar las 24 horas',sorted(H.contador.unique()),key='auditoria_med')
        hh=H[H.contador.eq(med)]
        dia=st.date_input('Fecha histórica',value=hh.fecha.max().date(),min_value=hh.fecha.min().date(),max_value=hh.fecha.max().date(),key='auditoria_dia_'+str(med))
        muestra=hh[hh.fecha.eq(pd.Timestamp(dia))][['fecha_hora','contador','zona','consumo_hora']].sort_values('fecha_hora')
        tabla(muestra)
        st.caption(f'Filas: {len(muestra)} de 24 esperadas; mediciones válidas: {muestra.consumo_hora.count()}.')
        graf(px.line(muestra,x='fecha_hora',y='consumo_hora',markers=True,title='Consumo real por hora',labels={'fecha_hora':'Fecha y hora','consumo_hora':'Consumo (unidad no documentada)'}))
    st.subheader('1. Consumo cero por código')
    fig = px.bar(t, x='estado', y='porcentaje_cero', color='estado',
                 color_discrete_map=COLORES, text_auto='.2f',
                 category_orders={'estado':['0','130','131','Sin código']})
    fig.update_traces(texttemplate='%{y:.2f}%', textposition='outside', cliponaxis=False)
    fig.update_layout(xaxis_title='Código de alarma', yaxis_title='Mediciones válidas con consumo cero (%)', showlegend=False)
    fig.update_yaxes(range=[0,110])
    graf(fig)
    st.caption('Cada porcentaje se calcula sobre las mediciones válidas del código correspondiente. Un consumo cero no equivale a un código cero.')
    with st.expander('Consultar tabla de estadísticas por código'):
        tabla(t.round(2))
    st.subheader('2. Calendario de nuevas activaciones')
    f1,f2=st.columns(2)
    codigos=f1.multiselect('Códigos visibles',['0','130','131'],default=['0','130','131'],key='cal_codigos')
    frecuencia=f2.radio('Agrupar activaciones por',['Día','Semana','Mes'],horizontal=True,key='cal_frecuencia')
    cal=A[A.estado.isin(codigos)].copy()
    if frecuencia=='Semana':
        cal['fecha']=cal.fecha.dt.to_period('W-SUN').dt.start_time
    elif frecuencia=='Mes':
        cal['fecha']=cal.fecha.dt.to_period('M').dt.start_time
    cal=cal.groupby(['fecha','estado']).size().reset_index(name='activaciones')
    if cal.empty:
        st.info('No hay activaciones para los filtros seleccionados.')
    else:
        fig=px.bar(cal,x='fecha',y='activaciones',color='estado',color_discrete_map=COLORES,
                   labels={'fecha':'Fecha','activaciones':'Nuevas activaciones','estado':'Código'})
        fig.update_layout(barmode='stack')
        fig.update_xaxes(type='date',rangeslider_visible=True)
        graf(fig)
    st.caption('Una activación es un cambio al código desde otro estado en el día anterior consecutivo; no se cuentan como nuevas alarmas los días de permanencia. Los filtros de esta gráfica no cambian los indicadores generales.')
    st.caption(f'Mediciones faltantes: {H.consumo_hora.isna().sum():,}. Duplicados contador-hora: {H.duplicated(["contador","fecha_hora"]).sum()}.')
    with st.expander('Consultar matriz de transiciones (opcional)'):
        b=D[D.salto.eq(1)]
        mat=pd.crosstab(b.anterior,b.estado).reindex(index=ORDEN,columns=ORDEN,fill_value=0)
        tabla(mat)
        st.caption('Filas: estado anterior. Columnas: estado actual. La diagonal indica permanencia; las demás celdas muestran cambios entre días consecutivos del mismo contador.')
    st.info('NaN significa ausencia de código registrado; no es equivalente al código 0.')
elif pagina.startswith('2') and vista_alarmas=='Activación y evidencias':
    k=st.radio('Código a investigar',['0','131','130','Sin código'],horizontal=True)
    a=A[A.estado.eq(k)].copy()
    if k=='0':
        st.markdown('### Hipótesis: habilitación del contador')
        # Cohorte de medidores seleccionados; primer evento y consumo de todo su historial.
        z=d[d.contador.isin(ids)&d.estado.eq('0')].groupby('contador').fecha.min().rename('fecha_0').to_frame()
        z=z.join(h[h.positivo].groupby('contador').fecha.min().rename('primer_positivo'))
        z['dias']=(z.primer_positivo-z.fecha_0).dt.days
        z=z[z.fecha_0.between(ini,fin_fecha)]
        sin=d[d.contador.isin(ids)&~d.contador.isin(d.loc[d.estado.eq('0'),'contador'])]
        metrics([('Con código 0 en el período',len(z)),('Primer consumo mismo día',pct(z.dias.eq(0).sum(),len(z))),('Consumo antes',int(z.dias.lt(0).sum())),('Sin 0 en todo el historial',sin.contador.nunique())])
        z['grupo']=np.select([z.dias.lt(0),z.dias.eq(0),z.dias.gt(0)],['Antes','Mismo día','Después'],default='Sin positivo observado')
        # Distribución temporal: día 0 = fecha de aparición del código 0.
        t=z.dias.dropna().astype(int).value_counts().sort_index().rename_axis('dias').reset_index(name='contadores')
        if t.empty:
            st.info('No hay contadores con primer consumo positivo observado para estos filtros.')
        else:
            fig=px.bar(t,x='dias',y='contadores',text='contadores',
                       title='Días transcurridos entre el código 0 y el primer consumo positivo',
                       labels={'dias':'Días calendario desde el código 0','contadores':'Número de contadores'})
            fig.update_traces(marker_color=['#16a34a' if v==0 else '#2563eb' if v>0 else '#dc2626' for v in t.dias],textposition='outside',cliponaxis=False,
                              hovertemplate='Días transcurridos: %{x}<br>Contadores: %{y}<extra></extra>')
            fig.update_xaxes(type='linear',dtick=5,zeroline=True)
            fig.update_yaxes(range=[0,max(1,t.contadores.max()*1.16)])
            graf(fig)
            st.caption('Día 0: primer consumo el mismo día del código 0. Días positivos: consumo posterior. Días negativos: consumo anterior. El intervalo se mide en días calendario, no en horas; no identifica la hora exacta de habilitación.')
        if z.dias.isna().any():
            st.caption(f'Contadores sin primer consumo positivo observado (excluidos del gráfico): {z.dias.isna().sum()}.')
        with st.expander('Línea de tiempo por contador (detalle interactivo)'):
            detalle=z.dropna(subset=['dias']).reset_index().sort_values(['dias','contador'])
            solo_posteriores=st.checkbox('Mostrar solo contadores que comienzan a consumir después',value=True,key='cero_timeline_posteriores')
            if solo_posteriores:
                detalle=detalle[detalle.dias.gt(0)]
            if detalle.empty:
                st.info('No hay contadores que cumplan esta selección.')
            else:
                fig=go.Figure()
                xx=[]; yy=[]
                for r in detalle.itertuples():
                    xx.extend([r.fecha_0,r.primer_positivo,None]); yy.extend([r.contador,r.contador,None])
                fig.add_trace(go.Scatter(x=xx,y=yy,mode='lines',line=dict(color='#94a3b8',width=3),hoverinfo='skip',showlegend=False))
                for campo,nombre,color,simbolo in [('fecha_0','Aparición del código 0','#16a34a','circle-open'),('primer_positivo','Primer consumo positivo','#2563eb','diamond')]:
                    fig.add_trace(go.Scatter(x=detalle[campo],y=detalle.contador,mode='markers',name=nombre,
                        marker=dict(color=color,size=11,symbol=simbolo,line=dict(width=2)),customdata=detalle[['dias']].to_numpy(),
                        hovertemplate='%{y}<br>%{x|%d/%m/%Y}<br>Días de diferencia: %{customdata[0]:.0f}<extra>'+nombre+'</extra>'))
                fig.update_layout(template='plotly_white',height=max(420,24*len(detalle)+110),xaxis_title='Fecha',yaxis_title='Contador',legend=dict(orientation='h',y=1.06),margin=dict(l=20,r=20,t=70,b=35))
                fig.update_yaxes(type='category',categoryorder='array',categoryarray=detalle.contador.tolist(),autorange='reversed')
                st.plotly_chart(fig,use_container_width=True)
                st.caption('Cada segmento une la fecha del código 0 con el primer consumo positivo. Si ambas fechas coinciden, los marcadores se superponen.')
        with st.expander('Consultar fechas y días transcurridos por contador'):
            tabla(z.reset_index().sort_values(['dias','contador']))
        otros=sin.groupby('contador').estado.agg(lambda x:', '.join(sorted(set(x)-{'Sin código'})) or 'Ninguno').rename('otros_codigos').to_frame();otros=otros.join(h[h.positivo].groupby('contador').fecha.min().rename('primer_consumo'))
        with st.expander('Contadores sin código 0: excepciones',expanded=True):tabla(otros)
        st.info('La habilitación es compatible con un evento único previo al consumo, pero no es un requisito observado en todos los contadores.')
    elif k=='131':
        st.markdown('### Hipótesis: inactividad cercana a 30 días')
        metrics([('Activaciones',len(a)),('29 días previos',int(a.dias_cero_previos.eq(29).sum())),('28–30 días',pct(a.dias_cero_previos.between(28,30).sum(),len(a))),('Menos de 28 días',int(a.dias_cero_previos.lt(28).sum()))])
        t=a.dias_cero_previos.value_counts().sort_index().rename_axis('dias').reset_index(name='activaciones');barras(t,'dias','activaciones','Racha estricta: días completos previos sin consumo')
        riesgo=D[D.salto.eq(1)&D.anterior.ne('131')].copy();riesgo['activa']=riesgo.estado.eq('131');r=riesgo.groupby('dias_cero_previos').activa.agg(casos='size',activaciones='sum').reset_index();r['tasa']=100*r.activaciones/r.casos
        graf(px.line(r,x='dias_cero_previos',y='tasa',markers=True,hover_data=['casos','activaciones'],title='Tasa de activación por racha exacta (%)'));tabla(r[r.dias_cero_previos.ge(26)])
        ex=a[a.dias_cero_previos.lt(28)].copy();st.markdown('**Excepciones: ¿la información faltante corta la racha?**');tabla(ex[['contador','fecha','dias_cero_previos','incompleto_30','positivo_dia_30','dias_sin_positivo_observado']])
        if not ex.empty:
            ex['evento']=ex.contador+' | '+ex.fecha.dt.strftime('%d/%m/%Y');m=ex.melt(id_vars='evento',value_vars=['dias_cero_previos','dias_sin_positivo_observado'],var_name='metodo',value_name='dias');graf(px.bar(m,x='evento',y='dias',color='metodo',barmode='group',title='Racha comprobada frente a ausencia de positivo observado'))
        st.warning('El segundo método no demuestra consumo cero en días faltantes. Los días con consumo positivo también deben investigarse.')
    elif k=='Sin código':
        st.markdown('### Hipótesis: ausencia de evento registrado')
        q=H[H.estado.eq('Sin código')]; valid=q.consumo_hora.dropna()
        metrics([('Registros',len(q)),('Consumo cero válido',pct(valid.eq(0).sum(),len(valid))),('Mediciones faltantes',q.consumo_hora.isna().sum())])
        t=D[D.salto.eq(1)&D.estado.eq('Sin código')].anterior.value_counts().rename_axis('estado').reset_index(name='casos'); barras(t,'estado','casos','Estado anterior a un día sin código','estado')
        st.info('NaN no significa consumo cero ni prueba ausencia de una anomalía. Puede ser ausencia de evento o de información. No se sustituye por 0.')
    else:
        st.markdown('### Hipótesis: flujo continuo anormal o posible fuga')
        t=pd.DataFrame({'horas':[24,48,72,96,120,144,168]});t['activaciones']=t.horas.map(lambda v:a.racha_fin_previo.ge(v).sum());t['horas']=t.horas.astype(str)+' h';barras(t,'horas','activaciones','Activaciones precedidas por al menos estas horas positivas')
        st.caption('Las barras son acumulativas; no deben sumarse.')
        riesgo=D[D.salto.eq(1)&D.anterior.ne('130')&D.completo].copy();riesgo['activa']=riesgo.estado.eq('130')
        c1,c2,c3=st.columns(3)
        with c1:u=st.slider('Mínimo horario del día',0.,40.,4.,.5)
        with c2:f=st.slider('Factor histórico mínimo (0 = no exigir)',0.,30.,0.,1.)
        with c3:hh=st.selectbox('Horas positivas previas mínimas',[0,24,48,72,96,168])
        regla=riesgo.minimo.ge(u)&riesgo.racha_fin_previo.ge(hh)
        if f>0:regla &= riesgo.factor.ge(f)
        tp=int((regla&riesgo.activa).sum());fp=int((regla&~riesgo.activa).sum());fn=int((~regla&riesgo.activa).sum());tn=int((~regla&~riesgo.activa).sum())
        metrics([('Activaciones detectadas',tp),('Falsos positivos',fp),('Sensibilidad',pct(tp,tp+fn)),('Precisión',pct(tp,tp+fp))])
        c1,c2=st.columns(2)
        with c1:
            tt=pd.DataFrame({'resultado':['Verdaderos positivos','Falsos positivos','Falsos negativos'],'casos':[tp,fp,fn]});graf(px.bar(tt,x='resultado',y='casos',text_auto=True,title='Resultado de la regla exploratoria'))
        with c2:
            riesgo['grupo']=np.where(riesgo.activa,'130','Sin activación');fig=px.scatter(riesgo.dropna(subset=['factor']),x='minimo',y='factor',color='grupo',color_discrete_map={'130':'#d97706','Sin activación':'#94a3b8'},hover_data=['contador','fecha'],title='Consumo mínimo y factor histórico');fig.add_vline(x=u,line_dash='dash');fig.add_hline(y=f,line_dash='dash');graf(fig)
        st.caption(f'Días elegibles: {len(riesgo)}; sin referencia histórica: {riesgo.factor.isna().sum()}; verdaderos negativos: {tn}. Referencia: mediana de las 30 observaciones previas, al menos 5 días completos sin código con mínimo positivo. Los factores faltantes no cumplen un umbral positivo.')
        with st.expander('Ver falsos positivos y activaciones omitidas'):tabla(riesgo.loc[regla.ne(riesgo.activa),['contador','fecha','estado','minimo','factor','racha_fin_previo','activa']])
        st.info('El umbral usa el día completo: explica retrospectivamente el código, no predice su activación a primera hora.')
elif pagina.startswith('2'):
    st.markdown('### ¿Qué ocurre cuando desaparece un código?')
    st.write('Una desactivación ocurre cuando un contador tiene un código un día y al día siguiente no tiene código registrado. No significa necesariamente que el problema físico haya sido resuelto.')
    ejemplo=pd.DataFrame({'Día':['Día 1','Día 2','Día 3','Día 4'],'Estado':['Sin código','130','130','Sin código'],'Evento':['Sin alarma registrada','Activación','Permanencia','Desactivación']})
    with st.expander('Ejemplo sencillo de activación y desactivación'):
        tabla(ejemplo)
    metrics([(f'Código {k}: desapariciones',len(F[F.anterior.eq(k)])) for k in ['0','130','131']])
    st.caption('Se cuentan cambios observados en días consecutivos. El filtro de fechas selecciona el primer día sin código; el inicio del episodio puede estar fuera del filtro.')
    codigo=st.radio('¿Qué código deseas explicar?',['130','131','0'],horizontal=True,key='salida_codigo')
    f=F[F.anterior.eq(codigo)].copy()
    if codigo=='130':
        st.subheader('¿Disminuye el flujo cuando desaparece el código 130?')
        pares=f[f.completo & f.completo_previo.eq(True)].copy()
        if pares.empty: st.info('No hay pares de días completos con estos filtros.')
        else:
            antes=pares.minimo_previo.mean(); despues=pares.minimo.mean(); baja=int(pares.minimo.lt(pares.minimo_previo).sum())
            metrics([('Último día con 130',f'{antes:.2f}'),('Primer día sin código',f'{despues:.2f}'),('Reducción promedio',pct(antes-despues,antes)),('Casos con disminución',f'{baja}/{len(pares)}')])
            t=pd.DataFrame({'Momento':['Último día con 130','Primer día sin código'],'Consumo mínimo promedio':[antes,despues]})
            fig=px.bar(t,x='Momento',y='Consumo mínimo promedio',color='Momento',color_discrete_sequence=['#d97706','#64748b'],text_auto='.2f',title='El flujo mínimo antes y después de desaparecer el código 130');fig.update_layout(showlegend=False);graf(fig)
            st.write('Primero se toma la menor medición horaria de cada día; luego se promedian esos mínimos entre los eventos con ambos días completos. Una caída respalda la hipótesis de flujo continuo anormal, sin demostrar una fuga real.')
            pares['Cambio']=np.select([pares.minimo.lt(pares.minimo_previo),pares.minimo.gt(pares.minimo_previo)],['Disminuye','Aumenta'],default='No cambia')
            t=pares.Cambio.value_counts().rename_axis('Cambio').reset_index(name='Eventos');graf(px.bar(t,x='Cambio',y='Eventos',color='Cambio',color_discrete_map={'Disminuye':'#16a34a','Aumenta':'#d97706','No cambia':'#64748b'},text_auto=True,title='¿En cuántos eventos disminuyó el consumo mínimo?'))
            with st.expander('Ver comparación por contador'): tabla(pares[['contador','fecha','minimo_previo','minimo','Cambio']])
    elif codigo=='131':
        st.subheader('¿Cuánto tarda en desaparecer el 131 cuando vuelve el consumo?')
        e=ep[ep.contador.isin(ids)&ep.estado.eq('131')&ep.activacion&ep.fin_observado].copy()
        e['salida']=e.fin+pd.Timedelta(days=1)
        e=e.merge(f[['contador','fecha']],left_on=['contador','salida'],right_on=['contador','fecha'])
        filas=[]
        for row in e.itertuples():
            g=h[h.contador.eq(row.contador)&h.fecha.between(row.inicio,row.fin)&h.positivo]
            retorno=g.fecha.min(); demora=(row.salida-retorno).days if pd.notna(retorno) else np.nan
            filas.append({'contador':row.contador,'inicio':row.inicio,'retorno':retorno,'salida':row.salida,'dias':demora})
        r=pd.DataFrame(filas,columns=['contador','inicio','retorno','salida','dias']); v=r.dropna(subset=['dias'])
        metrics([('Episodios evaluados',len(r)),('Retorno positivo observado',len(v)),('Salida en 1–2 días',pct(v.dias.between(1,2).sum(),len(v)))])
        if not v.empty:
            t=v.dias.astype(int).value_counts().sort_index().rename_axis('Días transcurridos').reset_index(name='Episodios')
            fig=px.bar(t,x='Días transcurridos',y='Episodios',text_auto=True,title='Días entre el retorno del consumo y el primer día sin código',color_discrete_sequence=['#dc2626']);fig.update_xaxes(dtick=1);graf(fig)
            st.write('Ejemplo: si vuelve a existir consumo el lunes y el miércoles aparece el estado sin código, transcurren dos días calendario. No sabemos la hora exacta de desactivación.')
            with st.expander('Ver fechas de retorno y desaparición'):tabla(r)
        else: st.info('No hay retorno positivo observado dentro de los episodios evaluables.')
        st.caption('Se incluyen episodios con inicio y salida observados; los casos sin retorno observado se excluyen del gráfico, no se consideran cero días.')
    else:
        st.subheader('Código 0: ¿cuánto dura el evento?')
        st.write(f'Se observan {len(f)} cambios de código 0 a sin código. Esto es compatible con un evento puntual de habilitación; no implica una avería ni su reparación.')
        if not f.empty:
            t=f.assign(Momento='Día siguiente sin código').groupby('Momento').size().reset_index(name='Eventos');graf(px.bar(t,x='Momento',y='Eventos',text_auto=True,color_discrete_sequence=['#16a34a'],title='Desapariciones observadas del código 0'))
    st.divider()
    st.subheader('Explorar un caso real antes y después de la activación')
    st.caption('Selecciona un contador y una fecha para ver el consumo real y los estados diarios. Las líneas con huecos indican información faltante.')
    k=st.selectbox('Código del evento',['131','130','0']);evs=A[A.estado.eq(k)].copy();evs['evento']=evs.contador+' | '+evs.fecha.dt.strftime('%Y-%m-%d')
    if evs.empty:st.info('No hay activaciones de este código con los filtros actuales.')
    else:
        v=st.selectbox('Contador y fecha',evs.evento);ev=evs[evs.evento.eq(v)].iloc[0];dias=st.slider('Días a cada lado del evento',1,60,35);freq=st.radio('Frecuencia',['Diaria','Horaria'],horizontal=True)
        lo=ev.fecha-pd.Timedelta(days=dias);hi=ev.fecha+pd.Timedelta(days=dias);g=d[d.contador.eq(ev.contador)&d.fecha.between(lo,hi)];q=g if freq=='Diaria' else h[h.contador.eq(ev.contador)&h.fecha.between(lo,hi)];x='fecha' if freq=='Diaria' else 'fecha_hora';y='total_completo' if freq=='Diaria' else 'consumo_hora'
        fig=go.Figure();fig.add_scatter(x=q[x],y=q[y],mode='lines',name='Consumo',connectgaps=False)
        for estado in ORDEN:
            z=q[q.estado.eq(estado)];fig.add_scatter(x=z[x],y=z[y],mode='markers',name=estado,marker=dict(color=COLORES[estado],size=5))
        fig.add_vline(x=ev.fecha.timestamp()*1000,line_dash='dash');fig.update_layout(title=f'{ev.contador} | {ev.fecha:%d/%m/%Y}',xaxis_rangeslider_visible=True,yaxis_title='Consumo (unidad no documentada)');graf(fig)
        graf(px.scatter(g,x='fecha',y='estado',color='estado',color_discrete_map=COLORES,hover_data=['horas','dias_cero_previos','minimo'],title='Estados diarios, incluso con consumo faltante'))
        st.caption('La ventana conserva días fuera del filtro de fechas para mostrar el contexto del evento.')
        tabla(g[['fecha','estado','horas','total_completo','minimo','dias_cero_previos']])
elif pagina.startswith('3'):
    c1,c2,c3,c4=st.columns(4)
    nivel=c1.selectbox('Nivel de análisis',['General','Zona','Contador'])
    fre=c2.selectbox('Frecuencia del modelo',['Horaria','Diaria'], help='Horaria: entrena con las mediciones originales; Diaria: entrena con sumas de 24 horas completas.')
    dias=int(c3.number_input('Horizonte (días)',1,365,7))
    agr=c4.selectbox('Agrupar resultados',['Original','Diaria','Semanal','Mensual'] if fre=='Horaria' else ['Original','Semanal','Mensual'],format_func=lambda a:fre if a=='Original' else a)
    n=dias*(24 if fre=='Horaria' else 1)
    st.caption(f'Frecuencia de entrenamiento: {fre.lower()} · {n:,} valores futuros por serie. Agrupar resultados solo cambia la visualización.')
    zs=sorted(h.zona.unique()); mapa=h.groupby('zona').contador.nunique()
    zona=None; entidad=None
    if nivel!='General':
        a,b=st.columns(2)
        zona=a.selectbox('Zona',zs)
        entidad=b.selectbox('Contador',sorted(h.loc[h.zona.eq(zona),'contador'].unique())) if nivel=='Contador' else zona
    fmt=lambda x:f'{x:,.2f}' if pd.notna(x) else 'Incompleto'
    if dias>=90: st.caption('Horizonte largo: menos ventanas de validación disponibles; sin validación no se declara ganador.')
    if nivel!='General':
        ids_pred=[entidad] if nivel=='Contador' else sorted(h.loc[h.zona.eq(zona),'contador'].unique())
        try:
            with st.spinner('Consultando pronósticos...'):
                s,met,val,vent,criterio,pred=competencia_guardada(h,tuple(ids_pred),fre,n)
        except ValueError as exc:
            st.warning(str(exc)); st.stop()
        idx_sel,dias_sel=filtrar_fechas_pronostico(pred.index,f'v14_{nivel}_{entidad}_{fre}_{dias}')
        pred=pred.loc[idx_sel]; n_sel=len(idx_sel)
        ganador=met.iloc[0].Modelo if not met.empty else None
        st.caption(f'{nivel} {entidad} · {pred.index[0]:%d/%m/%Y} – {pred.index[-1]:%d/%m/%Y} · Unidad no documentada')
        if ganador:
            total=pred[ganador].sum(min_count=n_sel)
            metrics([('Consumo previsto',fmt(total)),('Promedio diario',fmt(total/dias_sel)),('Modelo ganador',ganador),('Error · '+criterio,fmt(met.iloc[0][criterio])+(' %' if criterio=='WAPE (%)' else ' unidades'))])
        else: st.warning('Sin validación completa: se muestran tres proyecciones sin ganador confirmado.')
        vis=agrupar_visualizacion(pred,agr)
        mostrar=st.checkbox('Mostrar los tres pronósticos',value=not bool(ganador),disabled=not bool(ganador))
        historial_y_pronostico(h,ids_pred,pred[MODELOS if mostrar or not ganador else [ganador]],fre,agr,s.index.max()+pd.Timedelta(days=1 if fre=='Diaria' else 0,hours=1 if fre=='Horaria' else 0),f'v16_{nivel}_{entidad}_{fre}_{dias}')
        if ganador:
            graf(px.bar(met,x='Modelo',y=criterio,color='Modelo',text_auto='.2f',title='Competencia de modelos · menor error es mejor'))
            st.caption(f'{ganador} obtiene el menor {criterio} en las mismas ventanas históricas.')
        with st.expander('Tabla y descarga de predicciones'):
            tabla(vis.round(2)); st.download_button('Descargar pronósticos del período seleccionado',pred.to_csv().encode('utf-8-sig'),f'{entidad}_{fre}_{dias}.csv')
        with st.expander('Validación histórica y métricas técnicas'):
            st.caption(f'Períodos válidos: {s.notna().sum()}/{len(s)} · Ventanas: {len(vent)}')
            tabla(met.round(3)); tabla(vent)
            if not val.empty: graf(px.line(val[val.ventana.eq(val.ventana.min())],y=['Real']+MODELOS,title='Última ventana histórica'))
        if nivel=='Zona':
            with st.expander('Predicciones de los contadores de esta zona',expanded=True):
                filas=[]; series=[]
                for med in ids_pred:
                    try:
                        _,mm,_,_,cc,ff=competencia_guardada(h,(med,),fre,n)
                        if mm.empty: continue
                        win=mm.iloc[0].Modelo; v=ff[win].reindex(idx_sel); series.append(v.rename(med)); filas.append({'Contador':med,'Modelo':win,'Consumo previsto':v.sum(min_count=n_sel),'WAPE (%)':mm.iloc[0]['WAPE (%)'],'MAE':mm.iloc[0].MAE,'Criterio':cc})
                    except ValueError: continue
                rc=pd.DataFrame(filas)
                if not rc.empty:
                    tabla(rc.round(2)); graf(px.bar(rc.nlargest(10,'Consumo previsto'),x='Contador',y='Consumo previsto',title='Contadores con mayor consumo previsto'))
                    graf(px.bar(rc.Modelo.value_counts().rename_axis('Modelo').reset_index(name='Ganadores'),x='Modelo',y='Ganadores',title='Modelos ganadores en la zona'))
                    if len(series)==len(ids_pred):
                        bu=pd.concat(series,axis=1).sum(axis=1,min_count=len(ids_pred)); st.caption(f'Suma de pronósticos individuales (Bottom-up): {fmt(bu.sum(min_count=n_sel))}. Puede diferir del pronóstico directo.')
                st.caption(f'Contadores con ganador validado: {len(filas)}/{len(ids_pred)}')
    else:
        clave=archivo_resultado('consolidado',fre,dias); resultado=leer_resultado(clave)
        if resultado is None:
            progreso=st.progress(0,text='Consultando o calculando entidades pendientes...')
            resultado=consolidar(h,fre,lambda i,t:progreso.progress(i/t,text=f'{i}/{t} entidades'),dias=dias)
            guardar_resultado(clave,resultado); progreso.empty()
        total,puntos,validacion,errores=resultado
        if errores:
            with st.expander('Entidades sin evaluación completa'): tabla(pd.DataFrame(errores))
        if total.empty:
            st.warning('Sin ganadores validados para este horizonte. Seleccione Zona o Contador para consultar las tres proyecciones.'); st.stop()
        idx=pd.date_range(h.fecha_hora.max().normalize()+pd.Timedelta(days=1),periods=n,freq='D' if fre=='Diaria' else 'h')
        idx,dias_sel=filtrar_fechas_pronostico(idx,f'v14_general_{fre}_{dias}'); n_sel=len(idx)
        total=total[total.Fecha.isin(idx)].copy()
        gan=puntos[puntos.Ganador]; direct=total[total.Nivel.eq('Zona')]; cont=total[total.Nivel.eq('Contador')]
        bottom=cont.groupby(['Zona','Fecha']).agg(Seleccionado=('Seleccionado','sum'),cobertura=('Entidad','nunique')).reset_index()
        bottom['Seleccionado']=bottom.Seleccionado.where(bottom.cobertura.eq(bottom.Zona.map(mapa)))
        metodo=st.selectbox('Consolidación por zona',['Directa','Bottom-up'])
        base=direct if metodo=='Directa' else bottom
        matriz=base.pivot(index='Fecha',columns='Zona',values='Seleccionado').reindex(index=idx,columns=zs)
        suma=matriz.sum(axis=1,min_count=len(zs)).sum(min_count=n_sel)
        metrics([('Consumo previsto',fmt(suma)),('Promedio diario',fmt(suma/dias_sel)),('Contadores pronosticados',cont.Entidad.nunique()),('Zonas completas',int(matriz.notna().all().sum()))])
        st.caption(f'{idx[0]:%d/%m/%Y} – {idx[-1]:%d/%m/%Y} · Unidad no documentada · Método {metodo}')
        mv=agrupar_visualizacion(matriz,agr)
        historial_y_pronostico(h,sorted(h.contador.unique()),matriz.sum(axis=1,min_count=len(zs)).to_frame(f'Sistema · {metodo}'),fre,agr,h.fecha_hora.max()+pd.Timedelta(hours=1),f'v16_general_{fre}_{dias}')
        graf(px.bar(mv,barmode='group',title='Consumo previsto por zona') if len(mv)<=31 else px.line(mv,title='Consumo previsto por zona'))
        resumen=matriz.sum(min_count=n_sel).rename('Consumo previsto').rename_axis('Zona').reset_index(); resumen['Promedio diario']=resumen['Consumo previsto']/dias_sel
        if metodo=='Directa': resumen=resumen.merge(gan[gan.Nivel.eq('Zona')][['Zona','Modelo','WAPE (%)','MAE','Criterio']],on='Zona',how='left')
        tabla(resumen.round(2))
        gg=gan[gan.Nivel.eq('Contador')]; conteo=gan.groupby(['Nivel','Modelo']).size().reset_index(name='Series ganadas')
        graf(px.bar(conteo,x='Modelo',y='Series ganadas',color='Nivel',barmode='group',text_auto=True,title='Competencia general · modelos ganadores'))
        with st.expander('Consumo y modelo ganador por contador'):
            rc=cont.groupby(['Entidad','Zona','Modelo ganador']).Seleccionado.sum(min_count=n_sel).rename('Consumo previsto').reset_index().merge(gg[['Entidad','WAPE (%)','MAE','Criterio']],on='Entidad',how='left')
            zsel=st.multiselect('Filtrar zonas',zs,default=zs); msel=st.multiselect('Filtrar modelos',MODELOS,default=MODELOS)
            rc=rc[rc.Zona.isin(zsel)&rc['Modelo ganador'].isin(msel)]
            tabla(rc.sort_values('Consumo previsto',ascending=False).round(2)); graf(px.bar(rc.nlargest(10,'Consumo previsto'),x='Entidad',y='Consumo previsto',color='Zona',title='10 contadores con mayor consumo previsto'))
        with st.expander('Comparación de los tres modelos por entidad'):
            tabla(puntos.round(3)); st.download_button('Exportar métricas',puntos.to_csv(index=False).encode('utf-8-sig'),'competencia.csv')
        with st.expander('Predicción directa vs. Bottom-up'):
            compar=direct.groupby('Zona').Seleccionado.sum(min_count=n_sel).rename('Directa').to_frame().join(bottom.groupby('Zona').Seleccionado.sum(min_count=n_sel).rename('Bottom-up')).reset_index()
            graf(px.bar(compar,x='Zona',y=['Directa','Bottom-up'],barmode='group')); st.caption('La comparación de errores históricos corresponde al horizonte completo, no al intervalo visualizado.'); tabla(validacion.round(3))
        with st.expander('Tablas por fecha y descarga'):
            tabla(mv.round(2)); st.download_button('Descargar zonas agrupadas',mv.to_csv().encode('utf-8-sig'),'zonas.csv'); st.download_button('Exportar pronósticos del período seleccionado',total.to_csv(index=False).encode('utf-8-sig'),'pronosticos.csv')
    st.caption('Agrupar suma pronósticos sin volver a entrenar. Semanas y meses extremos pueden ser parciales. WAPE es el criterio principal; MAE si el consumo real total es cero. La selección no constituye una prueba final independiente. Pronósticos diarios y horarios se ajustan independientemente.')
elif pagina.startswith('4'):
    st.markdown('### Predicción de consumo' if False else '### ¿Qué ocurre al cambiar el horizonte o la frecuencia?')
    mostrar_prediccion = True
    
    st.caption('Predicción de consumo, no del código de alarma. Modelos independientes por contador o por zona completa.')
    c1,c2=st.columns(2)
    with c1: nivel=st.radio('Nivel de predicción',['Contador','Zona'],horizontal=True)
    with c2:
        if nivel=='Contador':
            zona_pred=st.selectbox('Zona del contador',sorted(h.zona.unique()))
            entidad=st.selectbox('Contador',sorted(h.loc[h.zona.eq(zona_pred),'contador'].unique()))
            ids_pred=[entidad]
        else:
            entidad=st.selectbox('Zona completa',sorted(h.zona.unique())); ids_pred=sorted(h.loc[h.zona.eq(entidad),'contador'].unique())
    if False:
        frecuencia=st.radio('Frecuencia de pronóstico',['Diaria','Horaria'],horizontal=True)
        dias=int(st.number_input('Horizonte de predicción (días)',min_value=1,max_value=365,value=7,step=1,key='v8_detalle'))
        horizonte=dias*(24 if frecuencia=='Horaria' else 1)
    else:
        frecuencia=st.radio('Frecuencia',['Horaria','Diaria'],horizontal=True)
        dias=int(st.number_input('Horizonte calendario (días)',min_value=1,max_value=365,value=7,step=1,key='v8_escenario'))
        horizonte=dias*(24 if frecuencia=='Horaria' else 1)
    def competencia(ids_pred,frecuencia,horizonte):
        return competencia_guardada(h,ids_pred,frecuencia,horizonte)
    try:
        with st.spinner('Consultando resultados guardados o calculando el escenario por primera vez...'):
            s,met,val,vent,criterio,pred=competencia(tuple(ids_pred),frecuencia,horizonte)
    except ValueError as exc:
        st.warning(str(exc)); st.stop()
    if met.empty:
        st.warning('No existe historial suficiente para validar un horizonte completo. Se muestran las tres proyecciones, sin métricas ni modelo ganador; no se puede estimar su precisión con esta base.')
        graf(px.line(pred,y=MODELOS,title='Proyecciones sin validación para el horizonte elegido'))
        tabla(pred.round(2))
        st.download_button('Descargar proyecciones sin validar',pred.to_csv().encode('utf-8-sig'),f'proyecciones_sin_validar_{entidad}_{frecuencia}_{dias}dias.csv','text/csv')
        st.stop()
    ganador=met.iloc[0].Modelo
    metrics([('Modelo seleccionado',ganador),('Error de selección',f'{met.iloc[0][criterio]:.2f}'+(' %' if criterio=='WAPE (%)' else '')),('Ventanas de prueba',len(vent)),('Períodos válidos',f'{s.notna().sum()}/{len(s)}')])
    st.success(f'Se elige {ganador} porque obtiene el menor {criterio} en las mismas ventanas históricas. Empates: menor MAE y orden alfabético.')
    st.markdown('**Tres modelos que compiten**')
    st.markdown('Ingenuo estacional: repite el último valor válido de la misma fase semanal. Ridge calendario: regresión regularizada con tendencia y calendario. Gradient Boosting: árboles de regresión potenciados para relaciones no lineales del calendario.')
    tabla(met.round(3))
    graf(px.bar(met,x='Modelo',y=criterio,color='Modelo',text_auto='.2f',title='Competencia fuera de muestra: menor error es mejor'))
    st.markdown('**Validación temporal**')
    tabla(vent)
    v=val[val.ventana.eq(val.ventana.min())].drop(columns='ventana'); graf(px.line(v,y=['Real']+MODELOS,title='Última ventana reservada: observado vs tres modelos'))
    st.caption('WAPE = suma de errores absolutos / suma de consumos reales absolutos × 100. Si el denominador es cero, se usa MAE. RMSE penaliza errores grandes; sesgo positivo indica sobreestimación. No se evalúan períodos sin consumo observado completo.')
    st.markdown('**Predicción futura: los tres modelos**')
    fig=go.Figure(); hist=s.iloc[-(30 if frecuencia=='Diaria' else 168):]; fig.add_scatter(x=hist.index,y=hist,mode='lines',name='Histórico',connectgaps=False)
    for m in MODELOS: fig.add_scatter(x=pred.index,y=pred[m],mode='lines',name=m,line=dict(width=4 if m==ganador else 1.5,dash='solid' if m==ganador else 'dot'))
    fig.update_layout(title=f'{nivel} {entidad} | predicción {frecuencia.lower()}',xaxis_rangeslider_visible=True,yaxis_title='Consumo (unidad no documentada)'); graf(fig)
    salida=pred.copy(); salida['Seleccionado']=pred[ganador]; salida.index.name='fecha'
    if False:
        opciones=['Original','Diaria','Semanal','Mensual'] if frecuencia=='Horaria' else ['Original','Semanal','Mensual']
        agr=st.radio('Agrupar predicción para visualizar',opciones,horizontal=True,key='v11_detalle_agr',format_func=lambda x: ('Horaria' if frecuencia=='Horaria' else 'Diaria') if x=='Original' else x)
        vis=agrupar_visualizacion(salida,agr)
        st.caption('Se suman los pronósticos existentes, sin nueva competencia; semanas y meses pueden ser parciales. No se modifica el WAPE original.')
        if agr!='Original': graf(px.bar(vis,y=MODELOS,barmode='group',title='Pronósticos agrupados de los tres modelos'))
        tabla(vis.round(2))
    else: tabla(salida.round(2))
    st.download_button('Descargar pronósticos de los tres modelos',salida.to_csv().encode('utf-8-sig'),f'prediccion_{entidad}_{frecuencia}_{horizonte}.csv','text/csv')
    st.caption('La selección se realiza sobre las ventanas de validación; no equivale a una prueba independiente final. No se interpreta WAPE como 100 menos precisión.')
    st.caption(f'Cohorte fija: {len(ids_pred)} contador(es). Se exige 24 mediciones válidas por contador-día (o una por contador-hora). Las zonas se modelan directamente; sus pronósticos pueden diferir de la suma de pronósticos individuales. No se imputan faltantes. Los modelos usan únicamente fechas conocidas y consumo histórico; no códigos futuros.')
    if pagina.startswith('4'):
        horizonte_a=int(st.number_input('Primer horizonte a comparar (días)',1,365,7,key='v8_a'))
        horizonte_b=int(st.number_input('Segundo horizonte a comparar (días)',1,365,200,key='v8_b'))
        if st.button('Comparar ambos horizontes y frecuencias'):
            filas=[]
            for fre,n in [(f,d*(24 if f=='Horaria' else 1)) for f in ['Diaria','Horaria'] for d in sorted(set([horizonte_a,horizonte_b]))]:
                try:
                    _,mm,_,vv,cc,_=competencia(tuple(ids_pred),fre,n)
                    if mm.empty:
                        st.warning(f"{fre} / {n}: sin validación completa; no se declara ganador."); continue
                    for row in mm.itertuples(index=False,name=None):
                        filas.append({'Escenario':f'{fre} / {n} pasos','Modelo':row[0],'MAE':row[1],'RMSE':row[2],'WAPE (%)':row[3],'Ventanas':len(vv),'Criterio':cc,'Ganador':row[0]==mm.iloc[0].Modelo})
                except ValueError as exc: st.warning(f'{fre} / {n}: {exc}')
            if filas:
                tt=pd.DataFrame(filas); tabla(tt.round(3)); graf(px.bar(tt,x='Escenario',y='WAPE (%)',color='Modelo',barmode='group',title='Cambio de horizonte y granularidad'))
        st.markdown('**Interpretación:** 200 días dejan poco historial para validación y pueden incluir cambios de régimen; no hay un año completo para validar estacionalidad anual. En horas aumenta la variabilidad y aparecen ciclos intradiarios. La selección debe repetirse para cada horizonte y entidad; no hay un ganador universal. WAPE entre frecuencias mide errores a distinta agregación, no una comparación estrictamente equivalente. Los modelos de calendario no anticipan fugas futuras ni cambios operativos desconocidos. La evaluación no constituye garantía futura.')


    if pagina.startswith('4'):
        st.markdown("""### Síntesis para el profesor
| Código | Hipótesis | Evidencia y excepciones |
|---|---|---|
| 0 | Habilitación | Inicio del consumo cercano al evento; hay medidores sin código 0. |
| 131 | Inactividad prolongada | Rachas cercanas a 30 días; faltantes interrumpen la racha estricta. |
| 130 | Posible fuga | Consumo continuo y mínimo elevado; el umbral aislado genera falsos positivos. |
| NaN | Sin evento registrado | No equivale a cero ni confirma ausencia de anomalías. |

**Conclusión:** el tiempo permite interpretar las alarmas con mayor profundidad que el promedio aislado.

### Límites
No conocemos las unidades de consumo ni el diccionario técnico. Los códigos son diarios; la hora exacta es desconocida. Los datos faltantes no se imputan. Los episodios truncados no se consideran cierres confirmados. Las reglas se exploran en el mismo dataset, sin validación independiente.
""")
        st.download_button('Exportar activaciones filtradas',A.to_csv(index=False).encode('utf-8-sig'),'activaciones.csv','text/csv')
        st.download_button('Exportar resumen diario filtrado',D.to_csv(index=False).encode('utf-8-sig'),'resumen_diario.csv','text/csv')
