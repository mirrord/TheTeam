import Markdown from 'react-markdown'
import remarkGfm from 'remark-gfm'

export default function AppMarkdown({ text }: { text: string }) {
  return (
    <article className="space-y-3 break-words leading-relaxed [&_h1]:text-xl [&_h2]:text-lg [&_h3]:font-semibold [&_ol]:list-decimal [&_ol]:pl-6 [&_ul]:list-disc [&_ul]:pl-6 [&_pre]:overflow-x-auto [&_pre]:bg-gray-950 [&_pre]:p-3">
      <Markdown skipHtml remarkPlugins={[remarkGfm]} components={{
        a: ({ href, children }) => /^https?:\/\//i.test(href ?? '')
          ? <a className="text-primary-400 underline" href={href} target="_blank" rel="noopener noreferrer">{children}</a>
          : <span>{children}</span>,
        img: ({ alt }) => <span>{alt}</span>,
      }}>
        {text}
      </Markdown>
    </article>
  )
}
