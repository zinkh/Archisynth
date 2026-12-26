/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Minimal JPEG EXIF reader: only the tags needed to recover the real field of view.
 */

/** Diagonal of a 36 x 24 mm frame. "35 mm equivalent" focal lengths refer to this diagonal. */
const FULL_FRAME_DIAGONAL_MM = Math.hypot(36, 24);

/** Main camera of most phones and tablets, used when a photo carries no EXIF focal length. */
export const DEFAULT_FOCAL_35MM = 26;

const TAG_EXIF_IFD = 0x8769;
const TAG_PIXEL_X = 0xa002;
const TAG_PIXEL_Y = 0xa003;
const TAG_FOCAL_35MM = 0xa405;

export interface ExifCameraInfo {
  focal35mm: number;
  pixelWidth?: number;
  pixelHeight?: number;
}

/** Reads the 35 mm equivalent focal length from a JPEG, or null when it is absent or unreadable. */
export function readExifCameraInfo(buffer: ArrayBuffer): ExifCameraInfo | null {
  try {
    const view = new DataView(buffer);
    if (view.getUint16(0) !== 0xffd8) return null;

    let offset = 2;
    while (offset + 4 <= view.byteLength) {
      const marker = view.getUint16(offset);
      // Compressed image data starts here: no more metadata segments
      if (marker === 0xffda || marker >> 8 !== 0xff) return null;
      const length = view.getUint16(offset + 2);
      const isExif =
        marker === 0xffe1 && view.getUint32(offset + 4) === 0x45786966 && view.getUint16(offset + 8) === 0;
      if (isExif) return readTiffBlock(view, offset + 10);
      offset += 2 + length;
    }
  } catch {
    // Truncated or malformed metadata: treat as missing
  }
  return null;
}

function readTiffBlock(view: DataView, tiff: number): ExifCameraInfo | null {
  const little = view.getUint16(tiff) === 0x4949;

  const readTags = (ifd: number): Map<number, number> => {
    const tags = new Map<number, number>();
    const count = view.getUint16(ifd, little);
    for (let i = 0; i < count; i++) {
      const entry = ifd + 2 + i * 12;
      const type = view.getUint16(entry + 2, little);
      if (type === 3) tags.set(view.getUint16(entry, little), view.getUint16(entry + 8, little));
      else if (type === 4) tags.set(view.getUint16(entry, little), view.getUint32(entry + 8, little));
    }
    return tags;
  };

  const exifOffset = readTags(tiff + view.getUint32(tiff + 4, little)).get(TAG_EXIF_IFD);
  if (!exifOffset) return null;
  const exif = readTags(tiff + exifOffset);
  const focal35mm = exif.get(TAG_FOCAL_35MM);
  if (!focal35mm) return null;
  return { focal35mm, pixelWidth: exif.get(TAG_PIXEL_X), pixelHeight: exif.get(TAG_PIXEL_Y) };
}

/**
 * True when the image still has the proportions it was captured with. A cropped photo keeps its
 * original focal length tag, which would then give a wrong field of view.
 */
export function isUncropped(info: ExifCameraInfo, aspect: number): boolean {
  if (!info.pixelWidth || !info.pixelHeight) return true;
  const captured = info.pixelWidth / info.pixelHeight;
  // Orientation may swap width and height
  return Math.min(Math.abs(captured / aspect - 1), Math.abs(captured * aspect - 1)) < 0.02;
}

/** Vertical field of view (degrees) of an image from its 35 mm equivalent focal length. */
export function verticalFovFromFocal35(focal35mm: number, aspect: number): number {
  const focalPerDiagonal = focal35mm / FULL_FRAME_DIAGONAL_MM;
  const heightPerDiagonal = 1 / Math.hypot(aspect, 1);
  return (2 * Math.atan(heightPerDiagonal / (2 * focalPerDiagonal)) * 180) / Math.PI;
}
