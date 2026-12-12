import './globals.css';

export const metadata = { title: '안전 AI — Safety Monitoring' };

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="ko">
      <body>{children}</body>
    </html>
  );
}
