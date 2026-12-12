import {
  BadGatewayException,
  BadRequestException,
  Controller,
  Get,
  Post,
  UploadedFile,
  UseInterceptors,
} from '@nestjs/common';
import { FileInterceptor } from '@nestjs/platform-express';
import { EventsGateway, SafetyEvent } from './events.gateway';

const AI_URL = process.env.AI_URL ?? 'http://localhost:8000';

interface DetectResult {
  detections: { label: string; confidence: number; bbox: number[] }[];
  summary: Record<string, number>;
  events: SafetyEvent[];
}

@Controller()
export class DetectController {
  constructor(private readonly gateway: EventsGateway) {}

  @Get('health')
  health() {
    return { status: 'ok', ai: AI_URL };
  }

  @Post('detect')
  @UseInterceptors(FileInterceptor('image'))
  async detect(@UploadedFile() image?: Express.Multer.File): Promise<DetectResult> {
    if (!image) throw new BadRequestException("'image' maydoni kerak");

    const form = new FormData();
    form.append('image', new Blob([new Uint8Array(image.buffer)], { type: image.mimetype }), image.originalname);

    let res: Response;
    try {
      res = await fetch(`${AI_URL}/predict`, { method: 'POST', body: form });
    } catch {
      throw new BadGatewayException(`AI servis ishlamayapti: ${AI_URL}`);
    }
    if (!res.ok) throw new BadGatewayException(`AI servis xatosi: ${res.status}`);

    const result = (await res.json()) as DetectResult;
    const alerts = result.events.filter((e) => e.severity !== 'info');
    if (alerts.length) this.gateway.broadcast(alerts);
    return result;
  }
}
