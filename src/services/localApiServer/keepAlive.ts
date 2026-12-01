import NativeApiKeepAlive from '../../specs/NativeApiKeepAlive';

let active = false;

/**
 * Keeps the process runnable while the local API server listens: iOS plays
 * a silent audio loop under the audio background mode, Android holds a
 * foreground service. Without it the OS suspends the app in the background
 * and the listener dies with it.
 */
export const startApiKeepAlive = (): void => {
  if (active) {
    return;
  }
  active = true;
  try {
    NativeApiKeepAlive.start();
  } catch (error) {
    console.warn('[apiKeepAlive] could not start:', error);
  }
};

export const stopApiKeepAlive = (): void => {
  if (!active) {
    return;
  }
  active = false;
  try {
    NativeApiKeepAlive.stop();
  } catch (error) {
    console.warn('[apiKeepAlive] could not stop:', error);
  }
};
