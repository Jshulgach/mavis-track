export function cameraRect(video, width, height) {
  const scale = Math.min(width / video.videoWidth, height / video.videoHeight);
  const frameWidth = scale * video.videoWidth;
  const frameHeight = scale * video.videoHeight;
  return {
    x: (width - frameWidth) / 2,
    y: (height - frameHeight) / 2,
    width: frameWidth,
    height: frameHeight,
  };
}

export function drawMirroredCamera(ctx, video, width, height) {
  if (!video || video.readyState < 2 || !video.videoWidth || !video.videoHeight) return false;
  const rect = cameraRect(video, width, height);
  ctx.fillStyle = '#090b18';
  ctx.fillRect(0, 0, width, height);
  ctx.save();
  ctx.translate(width, 0);
  ctx.scale(-1, 1);
  ctx.drawImage(video, rect.x, rect.y, rect.width, rect.height);
  ctx.restore();
  return true;
}
