import { useEffect, useState } from 'react'
import { HomePage } from './pages/HomePage'
import { Ch1Vectors } from './chapters/Ch1Vectors'
import { Ch2Transform } from './chapters/Ch2Transform'
import { Ch3Multiply } from './chapters/Ch3Multiply'
import { Ch4Elimination } from './chapters/Ch4Elimination'
import { Ch4DetInverse } from './chapters/Ch4DetInverse'
import { Ch6Subspaces } from './chapters/Ch6Subspaces'
import { Ch5DotProduct } from './chapters/Ch5DotProduct'
import { Ch8OrthoLeastSq } from './chapters/Ch8OrthoLeastSq'
import { Ch9ChangeOfBasis } from './chapters/Ch9ChangeOfBasis'
import { Ch6Eigen } from './chapters/Ch6Eigen'
import { Ch11QuadraticForms } from './chapters/Ch11QuadraticForms'
import { Ch7SVD } from './chapters/Ch7SVD'

function getHashRoute(): string {
  const raw = window.location.hash.replace(/^#/, '')
  return raw || '/'
}

export default function App() {
  const [route, setRoute] = useState<string>(getHashRoute)

  useEffect(() => {
    const onHash = () => setRoute(getHashRoute())
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [])

  const navigate = (next: string) => {
    window.location.hash = next
    setRoute(next)
    window.scrollTo({ top: 0, behavior: 'instant' as ScrollBehavior })
  }

  const match = route.match(/^\/chapter\/(\d+)/)
  if (match) {
    const id = Number(match[1])
    switch (id) {
      case 1:
        return <Ch1Vectors onNavigate={navigate} />
      case 2:
        return <Ch2Transform onNavigate={navigate} />
      case 3:
        return <Ch3Multiply onNavigate={navigate} />
      case 4:
        return <Ch4Elimination onNavigate={navigate} />
      case 5:
        return <Ch4DetInverse onNavigate={navigate} />
      case 6:
        return <Ch6Subspaces onNavigate={navigate} />
      case 7:
        return <Ch5DotProduct onNavigate={navigate} />
      case 8:
        return <Ch8OrthoLeastSq onNavigate={navigate} />
      case 9:
        return <Ch9ChangeOfBasis onNavigate={navigate} />
      case 10:
        return <Ch6Eigen onNavigate={navigate} />
      case 11:
        return <Ch11QuadraticForms onNavigate={navigate} />
      case 12:
        return <Ch7SVD onNavigate={navigate} />
    }
  }

  return <HomePage onNavigate={navigate} />
}
