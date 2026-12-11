# Guió de presentació · The Dynamics of Fame

**Durada prevista: 7 minuts.** Els temps indiquen quan començar i acabar cada diapositiva. Les indicacions en cursiva són per a qui presenta.

## 1. Predicció de pics de visites · 0:00–0:22

Imagineu que treballeu en un mitjà. Podeu anticipar quins temes despertaran prou interès aquesta setmana per preparar-hi un article avui? Ho hem estudiat amb les visites a 150 articles de la Viquipèdia en anglès i hem simulat què hauria passat si dos mitjans haguessin utilitzat les alertes.

## 2. Anticipar l’inici d’un pic · 0:22–1:05

Cada dia, per a cada article, fem una predicció sobre si començarà un pic en els set dies següents. Comparem les visites amb un llindar calculat sobre els trenta dies anteriors. Prenem el més alt entre el doble de la mediana i la mediana més tres rangs interquartílics. Si hi ha diversos dies alts seguits, comptem un sol episodi.

*Assenyaleu la línia temporal.*

Fem servir el 2022 com a historial i entrenem amb el 2023 i el 2024. El primer semestre del 2025 serveix per ajustar la configuració i el segon, per avaluar-la.

## 3. Els cinc dominis · 1:05–1:28

Tenim trenta articles de cadascun dels cinc dominis. Per exemple, Lionel Messi a esport, Albert Einstein a ciència i tecnologia i Björk a música. Són temes que poden rebre pics de visites per motius molt diferents. Per això vam voler comprovar què passava si entrenàvem un model per a cada domini.

## 4. Del model global als models per domini · 1:28–1:58

*Resseguiu l’esquema d’esquerra a dreta.*

Primer vam ajuntar els 150 articles per entrenar un sol model global. Després vam separar les dades i vam entrenar cinc models independents. Cada model local aprèn dels trenta articles del seu domini i fa prediccions per a aquests articles. Vam provar HistGradientBoosting i Random Forest amb els dos enfocaments i els vam comparar amb les mateixes finestres de prova.

## 5. Resultats en els 150 articles · 1:58–2:46

L’HistGradientBoosting global va obtenir la millor precisió mitjana, o AP, amb un 0,287. Aquesta mètrica ens ajuda a veure si les finestres en què realment comença un pic queden ben situades al rànquing de puntuacions. Només un 8,1 % de les finestres són positives.

Amb el llindar fixat, el global va anticipar 187 dels 307 episodis avaluables i els models locals en van anticipar 163. Per cobrir un episodi n’hi ha prou amb una alerta durant els set dies previs. Si mirem les alertes diàries del global, el 27,1 % van ser encertades.

## 6. Cobertura per domini · 2:46–3:20

*Assenyaleu la fila d’esport i les dues últimes columnes.*

L’esport és l’únic domini on el model local va cobrir més pics: 110 de 123, davant dels 106 del global. Si mirem l’AP, en esport el global queda lleugerament per davant. La cobertura compta episodis amb el llindar triat, mentre que l’AP resumeix el rendiment de les prediccions diàries quan variem aquest llindar.

## 7. Corbes PR i ROC · 3:20–3:57

Cada punt de les corbes correspon a un llindar diferent. A l’esquerra, la corba PR relaciona quantes finestres positives detectem i quina proporció de les alertes encerta. A la dreta, la corba ROC compara la taxa de veritables positius amb la de falsos positius.

*Assenyaleu el punt taronja.*

Aquest és el llindar triat en validació. Amb aquest punt de tall detectem un 38,1 % de les finestres positives de prova.

## 8. SHAP del model global · 3:57–4:30

El model global va emetre una alerta sobre la Billie Jean King Cup el 12 de novembre de 2025. El pic de visites va començar l’endemà.

El gràfic SHAP parteix d’un valor de referència calculat amb dades d’entrenament. Cada barra mostra quant apuja o abaixa la sortida del model una variable. La contribució més gran va ser la intensitat del trànsit la mateixa setmana de l’any anterior.

## 9. SHAP del model local d’esport · 4:30–5:00

El model local d’esport va alertar sobre l’Australian Open el 10 de juliol i el pic va començar l’endemà. La puntuació va ser del 64,9 %, per sobre del llindar del 18,6 %. El senyal més fort també va ser la intensitat del trànsit la mateixa setmana de l’any anterior. La barra blava indica que la freqüència de pics durant els darrers 365 dies va fer baixar una mica la puntuació.

## 10. Simulació d’una decisió editorial · 5:00–5:41

Què passaria si dos mitjans fessin servir el model global per decidir quins articles preparar? Cada dia revisem els temes per ordre de puntuació. El mitjà actua si la puntuació supera el llindar, si queda pressupost setmanal i si han passat almenys set dies des de l’última acció sobre el tema.

Preparar un article costa cent euros. Per cada encert, suposem un ingrés de tres-cents euros per al mitjà petit i de sis-cents per al gran. Per a cada mitjà vam triar el llindar amb millor saldo en validació.

## 11. Resultats de la simulació · 5:41–6:32

Durant les 26 setmanes de prova, el mitjà petit hauria preparat 51 articles i encertat 23 vegades, amb un saldo de 1.800 euros. El gran hauria preparat 182 articles i encertat 52 vegades, amb un saldo de 13.000 euros.

*Assenyaleu els saldos i els punts de les corbes.*

Els punts marquen els llindars triats en validació. Les corbes mostren el saldo amb altres llindars. El mitjà gran va encertar una proporció més baixa de les seves accions i tenia més ingressos per encert. Els pics són observats. Els costos i els ingressos són supòsits de la simulació.

## 12. Conclusions · 6:32–7:00

El model global va anticipar sis de cada deu pics avaluables. L’esport és l’únic domini on el model local va cobrir més pics. I, a la simulació, el model va generar beneficis per als dos mitjans. Això ens dona una manera de prioritzar quins temes val la pena mirar primer quan tenim un pressupost limitat. Gràcies.
