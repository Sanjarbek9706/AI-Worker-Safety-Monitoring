import { Module } from '@nestjs/common';
import { DetectController } from './detect.controller';
import { EventsGateway } from './events.gateway';

@Module({
  controllers: [DetectController],
  providers: [EventsGateway],
})
export class AppModule {}
