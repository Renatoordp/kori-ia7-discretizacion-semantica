SET GLOBAL local_infile = 1;

CREATE DATABASE IF NOT EXISTS kori_ia7 CHARACTER SET utf8mb4 COLLATE utf8mb4_spanish_ci;
USE kori_ia7;

DROP VIEW IF EXISTS v_edad_ref;
DROP VIEW IF EXISTS v_ingreso_ref;
DROP VIEW IF EXISTS v_horas_ref;
DROP VIEW IF EXISTS v_precio_ref;
DROP TABLE IF EXISTS compras;
DROP TABLE IF EXISTS personas;
DROP TABLE IF EXISTS hogares;
DROP TABLE IF EXISTS gdiarios_raw;
DROP TABLE IF EXISTS personas_raw;

CREATE TABLE personas_raw (
    Identif_hog VARCHAR(20),
    Fexp        VARCHAR(30),
    persona     VARCHAR(5),
    P03         VARCHAR(5),
    P04         VARCHAR(5),
    PA18_4      VARCHAR(10),
    PA37        VARCHAR(10),
    PA46        VARCHAR(10),
    i1703099    VARCHAR(20),
    i1706099    VARCHAR(20)
);

LOAD DATA LOCAL INFILE 'C:/Users/marti/Downloads/DATOS_ABIERTOS_ENIGHUR_v1/Bases de trabajo_csv/ENIGHUR2025_PERSONAS_INGRESOS.csv'
INTO TABLE personas_raw
CHARACTER SET latin1
FIELDS TERMINATED BY ',' OPTIONALLY ENCLOSED BY '"'
LINES TERMINATED BY '\r\n'
IGNORE 1 LINES
(@d,Identif_hog,Fexp,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,persona,@d,P03,P04,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,PA18_4,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,PA37,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,PA46,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,i1703099,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,i1706099,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d);

CREATE TABLE gdiarios_raw (
    Identif_hog VARCHAR(20),
    DIA         VARCHAR(5),
    GD1201E     VARCHAR(255),
    GD1205      VARCHAR(20),
    GD1206      VARCHAR(5),
    GD1209      VARCHAR(20)
);

LOAD DATA LOCAL INFILE 'C:/Users/marti/Downloads/DATOS_ABIERTOS_ENIGHUR_v1/Bases primarias_csv/ENIGHUR_F2_GDIARIOS_SECCION2.csv'
INTO TABLE gdiarios_raw
CHARACTER SET latin1
FIELDS TERMINATED BY ',' OPTIONALLY ENCLOSED BY '"'
LINES TERMINATED BY '\r\n'
IGNORE 1 LINES
(@d,Identif_hog,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,@d,DIA,@d,@d,@d,GD1201E,GD1205,GD1206,@d,@d,@d,GD1209,@d,@d,@d,@d,@d,@d);

CREATE TABLE hogares (
    id_hogar CHAR(15) PRIMARY KEY,
    fexp     DECIMAL(14,6)
);

INSERT INTO hogares
SELECT Identif_hog, MAX(CAST(Fexp AS DECIMAL(14,6)))
FROM personas_raw
GROUP BY Identif_hog;

CREATE TABLE personas (
    id_persona               CHAR(17) PRIMARY KEY,
    id_hogar                 CHAR(15) NOT NULL,
    num_persona              TINYINT,
    sexo                     TINYINT,
    edad                     TINYINT UNSIGNED,
    horas_semana             DECIMAL(5,1),
    semanas_buscando_trabajo SMALLINT,
    semanas_sin_trabajo      SMALLINT,
    ingreso_asalariado       DECIMAL(12,2),
    ingreso_cuenta_propia    DECIMAL(12,2),
    FOREIGN KEY (id_hogar) REFERENCES hogares(id_hogar)
);

INSERT INTO personas
SELECT
    CONCAT(Identif_hog, LPAD(TRIM(persona), 2, '0')),
    Identif_hog,
    CAST(TRIM(persona) AS UNSIGNED),
    CAST(NULLIF(TRIM(P03), '') AS UNSIGNED),
    CAST(NULLIF(TRIM(P04), '') AS UNSIGNED),
    CAST(NULLIF(NULLIF(TRIM(PA18_4), ''), '-1') AS DECIMAL(5,1)),
    CAST(NULLIF(NULLIF(TRIM(PA37), ''), '-1') AS SIGNED),
    CAST(NULLIF(NULLIF(TRIM(PA46), ''), '-1') AS SIGNED),
    CAST(NULLIF(NULLIF(TRIM(i1703099), ''), '-1') AS DECIMAL(12,2)),
    CAST(NULLIF(NULLIF(TRIM(i1706099), ''), '-1') AS DECIMAL(12,2))
FROM personas_raw;

CREATE TABLE compras (
    id_compra     INT AUTO_INCREMENT PRIMARY KEY,
    id_hogar      CHAR(15) NOT NULL,
    dia           TINYINT,
    producto      VARCHAR(255),
    cantidad      DECIMAL(10,2),
    unidad_medida TINYINT,
    valor_pagado  DECIMAL(10,2),
    FOREIGN KEY (id_hogar) REFERENCES hogares(id_hogar)
);

SET FOREIGN_KEY_CHECKS = 0;

INSERT INTO compras (id_hogar, dia, producto, cantidad, unidad_medida, valor_pagado)
SELECT Identif_hog, CAST(NULLIF(TRIM(DIA), '') AS UNSIGNED), TRIM(GD1201E),
       CAST(NULLIF(TRIM(GD1205), '') AS DECIMAL(10,2)), CAST(NULLIF(TRIM(GD1206), '') AS UNSIGNED),
       CAST(NULLIF(NULLIF(TRIM(GD1209), ''), '-1') AS DECIMAL(10,2))
FROM gdiarios_raw WHERE LEFT(Identif_hog, 2) BETWEEN '01' AND '06';

INSERT INTO compras (id_hogar, dia, producto, cantidad, unidad_medida, valor_pagado)
SELECT Identif_hog, CAST(NULLIF(TRIM(DIA), '') AS UNSIGNED), TRIM(GD1201E),
       CAST(NULLIF(TRIM(GD1205), '') AS DECIMAL(10,2)), CAST(NULLIF(TRIM(GD1206), '') AS UNSIGNED),
       CAST(NULLIF(NULLIF(TRIM(GD1209), ''), '-1') AS DECIMAL(10,2))
FROM gdiarios_raw WHERE LEFT(Identif_hog, 2) BETWEEN '07' AND '12';

INSERT INTO compras (id_hogar, dia, producto, cantidad, unidad_medida, valor_pagado)
SELECT Identif_hog, CAST(NULLIF(TRIM(DIA), '') AS UNSIGNED), TRIM(GD1201E),
       CAST(NULLIF(TRIM(GD1205), '') AS DECIMAL(10,2)), CAST(NULLIF(TRIM(GD1206), '') AS UNSIGNED),
       CAST(NULLIF(NULLIF(TRIM(GD1209), ''), '-1') AS DECIMAL(10,2))
FROM gdiarios_raw WHERE LEFT(Identif_hog, 2) BETWEEN '13' AND '18';

INSERT INTO compras (id_hogar, dia, producto, cantidad, unidad_medida, valor_pagado)
SELECT Identif_hog, CAST(NULLIF(TRIM(DIA), '') AS UNSIGNED), TRIM(GD1201E),
       CAST(NULLIF(TRIM(GD1205), '') AS DECIMAL(10,2)), CAST(NULLIF(TRIM(GD1206), '') AS UNSIGNED),
       CAST(NULLIF(NULLIF(TRIM(GD1209), ''), '-1') AS DECIMAL(10,2))
FROM gdiarios_raw WHERE LEFT(Identif_hog, 2) NOT BETWEEN '01' AND '18';

SET FOREIGN_KEY_CHECKS = 1;

CREATE VIEW v_edad_ref AS
SELECT
    id_persona,
    edad,
    edad AS edad_bin,
    CASE
        WHEN edad <= 24 THEN 'range1'
        WHEN edad <= 34 THEN 'range2'
        WHEN edad <= 44 THEN 'range3'
        WHEN edad <= 64 THEN 'range4'
        ELSE 'range5'
    END AS rango_ref
FROM personas
WHERE edad >= 15;

CREATE VIEW v_ingreso_ref AS
SELECT
    id_persona,
    ingreso_asalariado AS ingreso,
    ingreso_asalariado AS ingreso_bin,
    CASE
        WHEN ingreso_asalariado < 470  THEN 'range1'
        WHEN ingreso_asalariado < 940  THEN 'range2'
        WHEN ingreso_asalariado < 1410 THEN 'range3'
        ELSE 'range4'
    END AS rango_ref
FROM personas
WHERE ingreso_asalariado IS NOT NULL;

CREATE VIEW v_horas_ref AS
SELECT
    id_persona,
    horas_semana AS horas,
    horas_semana AS horas_bin,
    CASE
        WHEN horas_semana < 30  THEN 'range1'
        WHEN horas_semana < 40  THEN 'range2'
        WHEN horas_semana = 40  THEN 'range3'
        WHEN horas_semana <= 60 THEN 'range4'
        ELSE 'range5'
    END AS rango_ref
FROM personas
WHERE horas_semana BETWEEN 1 AND 112;

CREATE VIEW v_precio_ref AS
SELECT
    id_compra,
    valor_pagado AS precio,
    valor_pagado AS precio_bin,
    CASE
        WHEN valor_pagado < 1  THEN 'range1'
        WHEN valor_pagado < 5  THEN 'range2'
        WHEN valor_pagado < 20 THEN 'range3'
        ELSE 'range4'
    END AS rango_ref
FROM compras
WHERE valor_pagado > 0;

SELECT 'hogares' AS tabla, COUNT(*) AS filas FROM hogares
UNION ALL SELECT 'personas', COUNT(*) FROM personas
UNION ALL SELECT 'compras',  COUNT(*) FROM compras;

SELECT COUNT(*) AS compras_sin_hogar
FROM compras c LEFT JOIN hogares h ON h.id_hogar = c.id_hogar
WHERE h.id_hogar IS NULL;

SELECT 'edad' AS v, rango_ref, COUNT(*) AS n FROM v_edad_ref GROUP BY rango_ref
UNION ALL SELECT 'ingreso', rango_ref, COUNT(*) FROM v_ingreso_ref GROUP BY rango_ref
UNION ALL SELECT 'horas',   rango_ref, COUNT(*) FROM v_horas_ref   GROUP BY rango_ref
UNION ALL SELECT 'precio',  rango_ref, COUNT(*) FROM v_precio_ref  GROUP BY rango_ref
ORDER BY 1, 2;