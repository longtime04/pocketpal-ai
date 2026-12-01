#import <Foundation/Foundation.h>
#import <AVFoundation/AVFoundation.h>
#import <React/RCTBridgeModule.h>

/**
 * Keeps the process runnable while the local API server listens, by looping
 * a silent audio buffer under the `audio` background mode. Without it iOS
 * suspends the app in the background and the TCP listener dies with it.
 */
@interface ApiKeepAliveModule : NSObject <RCTBridgeModule>
@property (nonatomic, strong) AVAudioPlayer *player;
@end

@implementation ApiKeepAliveModule

RCT_EXPORT_MODULE(ApiKeepAliveModule)

+ (BOOL)requiresMainQueueSetup
{
  return NO;
}

/** One second of 44.1kHz 16-bit mono silence as a WAV container. */
- (NSData *)silentWavData
{
  const uint32_t sampleRate = 44100;
  const uint32_t dataBytes = sampleRate * 2;
  NSMutableData *data = [NSMutableData dataWithCapacity:44 + dataBytes];
  char header[44];
  memcpy(header, "RIFF", 4);
  uint32_t chunkSize = 36 + dataBytes;
  memcpy(header + 4, &chunkSize, 4);
  memcpy(header + 8, "WAVEfmt ", 8);
  uint32_t subchunkSize = 16;
  memcpy(header + 16, &subchunkSize, 4);
  uint16_t audioFormat = 1;
  memcpy(header + 20, &audioFormat, 2);
  uint16_t channels = 1;
  memcpy(header + 22, &channels, 2);
  memcpy(header + 24, &sampleRate, 4);
  uint32_t byteRate = sampleRate * 2;
  memcpy(header + 28, &byteRate, 4);
  uint16_t blockAlign = 2;
  memcpy(header + 32, &blockAlign, 2);
  uint16_t bitsPerSample = 16;
  memcpy(header + 34, &bitsPerSample, 2);
  memcpy(header + 36, "data", 4);
  memcpy(header + 40, &dataBytes, 4);
  [data appendBytes:header length:44];
  [data increaseLengthBy:dataBytes];
  return data;
}

- (void)resumeAfterInterruption:(NSNotification *)note
{
  NSNumber *type = note.userInfo[AVAudioSessionInterruptionTypeKey];
  if (type.unsignedIntegerValue != AVAudioSessionInterruptionTypeEnded) {
    return;
  }
  dispatch_async(dispatch_get_main_queue(), ^{
    if (self.player && !self.player.isPlaying) {
      [[AVAudioSession sharedInstance] setActive:YES error:nil];
      [self.player play];
    }
  });
}

RCT_EXPORT_METHOD(start)
{
  dispatch_async(dispatch_get_main_queue(), ^{
    if (self.player.isPlaying) {
      return;
    }
    AVAudioSession *session = [AVAudioSession sharedInstance];
    [session setCategory:AVAudioSessionCategoryPlayback
                    mode:AVAudioSessionModeDefault
                 options:AVAudioSessionCategoryOptionMixWithOthers
                   error:nil];
    [session setActive:YES error:nil];
    if (!self.player) {
      self.player = [[AVAudioPlayer alloc] initWithData:[self silentWavData]
                                                  error:nil];
      self.player.numberOfLoops = -1;
      self.player.volume = 1.0;
      [self.player prepareToPlay];
      [[NSNotificationCenter defaultCenter]
          addObserver:self
             selector:@selector(resumeAfterInterruption:)
                 name:AVAudioSessionInterruptionNotification
               object:session];
    }
    [self.player play];
  });
}

RCT_EXPORT_METHOD(stop)
{
  dispatch_async(dispatch_get_main_queue(), ^{
    [self.player stop];
    [[AVAudioSession sharedInstance]
        setActive:NO
        withOptions:AVAudioSessionSetActiveOptionNotifyOthersOnDeactivation
              error:nil];
  });
}

@end
