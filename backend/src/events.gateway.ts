import { WebSocketGateway, WebSocketServer } from '@nestjs/websockets';
import type { Server } from 'socket.io';

export interface SafetyEvent {
  title: string;
  detail: string;
  severity: 'danger' | 'warning' | 'info';
}

const REPEAT_MS = 5000; // bir xil ogohlantirish 5 soniyada bir martadan ko'p yuborilmaydi

@WebSocketGateway({ cors: { origin: '*' } })
export class EventsGateway {
  @WebSocketServer() server: Server;
  private lastSent = new Map<string, number>();

  broadcast(events: SafetyEvent[]) {
    const now = Date.now();
    for (const e of events) {
      if (now - (this.lastSent.get(e.title) ?? 0) < REPEAT_MS) continue;
      this.lastSent.set(e.title, now);
      this.server.emit('alert', { ...e, time: new Date(now).toISOString() });
    }
  }
}
