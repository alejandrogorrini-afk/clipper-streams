# Clipper

Convierte un stream o video largo en clips verticales (9:16) listos para TikTok, Reels y Shorts,
con subtítulos, título y la cámara del streamer encuadrada. Todo corre en tu computador:
no necesitas cuentas ni pagar servicios.

## Qué hace
1. Recibe un link de **Twitch, YouTube o Kick** (VOD o directo) o un **video de tu computador**.
2. Busca los mejores momentos con la actividad del chat, los gritos y lo que se dice.
3. Una IA local (Ollama) elige los clips y les pone título.
4. Corta cada clip en vertical con subtítulos animados y te deja descargarlo.

## Instalar (una vez)
1. Arriba en esta página, pulsa el botón verde **Code → Download ZIP** y descomprime el archivo
   donde quieras (por ejemplo, en Documentos).
2. Dentro de la carpeta, haz doble clic en:

| Sistema | Archivo |
|---|---|
| Windows 10/11 | `Instalar (Windows).bat` |
| macOS | `Instalar (Mac).command` |

3. Espera a que termine. Tarda unos 10-20 minutos la primera vez (descarga unos 6 GB). Detalles y problemas comunes en
[docs/INSTALAR.md](docs/INSTALAR.md).

## Usar
Doble clic en `Abrir Clipper.bat` (Windows) o `Abrir Clipper.command` (Mac).
Se abre una página en tu navegador:

1. Pega el link del stream o la ruta de un video.
2. Elige cuántos clips quieres, el idioma y la duración.
3. Pulsa **Generar clips** y espera. Cada clip aparece con su vista previa,
   un botón para descargarlo y el texto listo para copiar.

Los clips quedan en la carpeta `output/` (botón **Abrir carpeta**).

## Preguntas frecuentes
- **¿Cuesta algo?** No para uso personal. Todo corre en tu computador, sin cuentas ni suscripciones.
- **¿Se suben mis videos a internet?** No. Solo se descarga el stream que pegas; el análisis,
  la IA y los clips se hacen en tu equipo.
- **¿Cuánto tarda?** Depende del largo del stream y de tu equipo: con una GPU es bastante más
  rápido. La primera vez tarda más porque descarga el modelo de voz.
- **¿Publica en TikTok por mí?** No. Te deja los clips listos para que tú los subas.

## Usarlo desde la terminal
```bash
uv run clipper run "https://www.twitch.tv/videos/123456789" --clips 3 --lang es
uv run clipper run "C:\Videos\mi_stream.mp4" --clips 5
uv run clipper doctor   # revisa qué falta
```
Todas las opciones: `uv run clipper run --help`. Ajustes avanzados: copia `.env.example` a `.env`.

## Requisitos
- Windows 10/11 o macOS 12+, 16 GB de RAM recomendados.
- Una GPU ayuda pero no es obligatoria: sin ella todo funciona, solo más lento.

## Licencia y derechos de autor
Clipper es gratis para uso personal y sin fines comerciales, con la licencia
[PolyForm Noncommercial 1.0.0](LICENSE). Puedes usarlo, modificarlo y compartirlo para tus
proyectos personales, tu aprendizaje o como hobby. **No puedes venderlo ni usarlo con fines
comerciales** (por ejemplo, en una agencia o para un negocio) sin permiso de los autores.
Si quieres usarlo de forma comercial, pídenos permiso abriendo un issue en este repositorio.

Clipper solo procesa videos que tú le das. Antes de publicar clips de otra persona, asegúrate
de tener su permiso, y revisa los términos de uso de Twitch, YouTube y Kick sobre descargar
contenido. Los componentes de terceros y sus licencias están en
[THIRD_PARTY.md](THIRD_PARTY.md).
